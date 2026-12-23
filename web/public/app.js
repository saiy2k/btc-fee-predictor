// The fee board. Everything on the page comes from one object, the shape of data/sample.json.

// The only place that knows where the data comes from. web/tools/board.py writes it at every block: to Firestore for
// the public page, and to data/board.json for a local one, which falls back to the sample.
const LIVE = "https://firestore.googleapis.com/v1/projects/sat-the-standard/databases/(default)/documents/Fee_board/latest";
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
async function load() {
  if (!LOCAL) {
    const r = await fetch(LIVE, { cache: "no-store" });
    if (!r.ok) throw new Error(`Firestore: HTTP ${r.status}`);
    return JSON.parse((await r.json()).fields.board.stringValue);
  }
  for (const file of ["data/board.json", "data/sample.json"]) {
    const r = await fetch(file, { cache: "no-cache" });
    if (r.ok) return r.json();
    if (r.status !== 404) throw new Error(`${file}: HTTP ${r.status}`);
  }
  throw new Error("no fee data");
}
const REFRESH_MS = 60_000;
const STALE_MIN = 15;   // the publisher confirms the newest block every 5 minutes, however long the block takes

const $ = (id) => document.getElementById(id);
const state = { data: null, stale: false, tab: null, horizon: null, visual: "dots", hidden: {} };   // tab: a horizon or "more"; visual: dots or chart, on the main view; hidden: competitors taken off the chart, per horizon

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in node ? (node[k] = v) : node.setAttribute(k, v);
  node.append(...children);
  return node;
}
function svg(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

const rate = (v) => (v == null ? "–" : v.toFixed(2));
const avgRate = (s) => rate(s.avg_cost / state.data.tx_vsize);   // avg_cost is in sats for a typical payment
const whole = (v) => Math.round(v).toLocaleString("en");
const percent = (s) => `${Math.round((100 * s.on_time) / s.scored)}%`;
const day = (t) => new Date(t * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" });
const clock = (t) => new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });

function ago(t) {
  const min = Math.max(0, Math.round((Date.now() / 1000 - t) / 60));
  if (min < 1) return "just now";
  if (min < 120) return `${min} min ago`;
  return `${Math.round(min / 60)} hours ago`;
}

const isStale = () => !state.data.sample && Date.now() / 1000 - state.data.checked_at > STALE_MIN * 60;

function renderStatus() {
  const { tip, sample, checked_at } = state.data;
  $("stale").hidden = !state.stale;
  $("stale-note").textContent = state.stale
    ? `Updates stopped ${ago(checked_at)}, on ${day(checked_at)} at ${clock(checked_at)} UTC. Fees have probably changed since, so don’t use these to pay.` : "";
  const block = `Block ${tip.height.toLocaleString("en")}`;
  $("status").textContent = sample
    ? `Sample data from ${day(tip.seen_at)}, ${clock(tip.seen_at)} UTC · ${block}`
    : `${block} · ${ago(tip.seen_at)}`;
}

const views = () => [...state.data.tabs, { id: "more", label: "Details" }];

function renderTabs() {
  $("tabs").replaceChildren(...views().map((t) => {
    const on = t.id === state.tab;
    const b = el("button", { type: "button", role: "tab", id: `tab-${t.id}`, tabIndex: on ? 0 : -1 }, t.label);
    b.setAttribute("aria-selected", on);
    b.setAttribute("aria-controls", "panel");
    b.onclick = () => select(t.id);
    b.onkeydown = (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      const all = views();
      select(all[(all.indexOf(t) + step + all.length) % all.length].id);
      $(`tab-${state.tab}`).focus();
    };
    return b;
  }));
  $("panel").setAttribute("aria-labelledby", `tab-${state.tab}`);
}

const DOTS = 24;
const FEW = 100;   // blocks: below this, on-time rates still move by several points from day to day

function scoredNote(n) {
  const since = day(state.data.since);
  if (!n) return `Our bids started on ${since}. Scores appear once the next blocks are in.`;
  return `Scored on the same ${n === 1 ? "block" : `${whole(n)} blocks`} since ${since}.${n < FEW ? " Too few to judge yet." : ""}`;
}

// The race was bid with an earlier plan, so its result stands apart from the running score.
function raceNote(tab) {
  const { race } = state.data;
  if (!race) return "";
  const by = new Map(tab.services.map((s) => [s.id, s]));
  const duels = tab.services.filter((s) => s.race?.scored && s.against).map((s) => {
    const us = by.get(s.against).race, off = Math.round(100 * (1 - us.avg_cost / s.race.avg_cost));
    return `${percent(us)} on time against ${s.name}’s ${percent(s.race)}, ${Math.abs(off)}% ${off < 0 ? "dearer" : "cheaper"}`;
  });
  return duels.length ? `Race of ${day(race.start)} to ${day(race.end)}, with an earlier bidding plan: ${duels.join("; ")}.` : "";
}

// The main view: what to pay, and how we and the logged services did on the same blocks.
function renderPay(tab) {
  const { tx_vsize, since } = state.data;
  const ours = tab.services.find((s) => s.ours);
  // Without the fee data we can't bid, and the next chance is the next block.
  const none = ours.quote == null, target = tab.k === 1 ? "the next block" : `the next ${tab.k} blocks`;
  $("ask").textContent = none ? (state.stale ? `We had no rate for ${target} when updates stopped` : `No rate for ${target} right now`)
    : state.stale ? "Our last bid, now out of date" : tab.k === 1 ? "To get into the next block, pay" : `To get in within the next ${tab.k} blocks, pay`;
  $("hero").textContent = none ? "" : rate(ours.quote);
  $("hero").parentElement.hidden = none;
  $("typical").textContent = !none ? `About ${whole(ours.quote * tx_vsize)} sats for a typical payment`
    : state.stale ? "" : "We couldn’t work one out at the last block, and will try again at the next.";

  const need = tab.history.needed.slice(-DOTS);
  const short = new Date(since * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
  const head = el("div", { className: "head" }, el("span"), el("span", { className: "num" }, "Got in", el("small", {}, `since ${short}`)),
    el("span", { className: "num" }, "Avg fee", el("small", {}, "sat/vB")), el("span", { className: "num" }, "vs ours"));
  // Each of our bids, followed by the services it was tuned against (docs/beat-mempool-core-log.md).
  const scored = tab.services.filter((s) => s.scored && tab.history.bids[s.id]);
  const mine = scored.filter((s) => s.ours);
  const match = (s) => mine.find((o) => o.id === s.against) ?? ours;
  const groups = mine.map((o) => [o, ...scored.filter((s) => !s.ours && match(s) === o)]);
  const chart = state.visual === "chart" && mine.length > 0;
  const rows = groups.flatMap((g, gi) => g.map((s) => [s, gi])).map(([s, gi]) => {
    const bids = tab.history.bids[s.id].slice(-DOTS);
    const got = bids.filter((v, i) => v >= need[i]).length;
    const dots = el("span", { className: "trail" },
      el("span", { className: "dots", role: "img", tabIndex: 0, "data-group": gi,
        "aria-label": `Got in ${got} of the last ${bids.length} blocks. Arrow keys step through the blocks.` },
        ...bids.map((v, i) => el("i", { className: v >= need[i] ? "in" : "out" }))),
      el("span", { className: "count", ariaHidden: "true" }, `${got} of last ${bids.length}`));
    const diff = Math.round(100 * (s.avg_cost / match(s).avg_cost - 1));   // about the row's service, like the other columns
    const vs = s.ours ? "" : diff === 0 ? "the same" : `${Math.abs(diff)}% ${diff < 0 ? "less" : "more"}`;
    const name = el("span", {}, s.name, ...(s.ours && mine.length > 1 ? [el("small", {}, s.detail)] : []));
    const cls = (s.ours ? (s === mine[0] ? "row ours" : "row ours group") : "row") + (chart ? " flat" : "");
    return el("div", { className: cls }, name,
      el("span", { className: "num" }, percent(s)), el("span", { className: "num" }, avgRate(s)),
      el("span", { className: "num" }, vs), ...(chart ? [] : [dots]));
  });
  $("record").replaceChildren(...(rows.length ? [head, ...rows] : []));
  $("visual").hidden = !rows.length;
  $("visual").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.visual === state.visual));
  $("dots-key").hidden = chart;
  $("plot").hidden = !chart;
  blockReadout(tab, groups, need);
  if (chart) renderChart(tab);
  $("record-note").textContent = scoredNote(ours.scored);
  $("race-note").textContent = raceNote(tab);

  const rest = tab.services.filter((s) => s.ours_there && s.quote != null);
  $("unscored").textContent = rest.length
    ? `Also quoting now: ${rest.map((s) => `${s.name} ${rate(s.quote)}`).join(" · ")}` : "";
}

// Hover, tap or arrow keys on a row of dots: the same block is marked in every row of that comparison (one of our
// bids and the services it was tuned against), and the tip lists their bids.
function blockReadout(tab, groups, need) {
  const tips = tab.history.tips.slice(-DOTS), last = need.length - 1;
  const mark = (ok) => el("i", { className: `key ${ok ? "ok" : "late-dot"}` });
  const rows = [...$("record").querySelectorAll(".dots")];
  let at = null;
  const hide = () => {
    at = null;
    $("tip").hidden = true;
    rows.forEach((d) => d.querySelector(".at")?.classList.remove("at"));
  };
  const show = (i, dots) => {
    at = Math.max(0, Math.min(last, i));
    const group = dots.dataset.group, order = groups[group], bids = order.map((s) => tab.history.bids[s.id].slice(-DOTS));
    rows.forEach((d) => [...d.children].forEach((dot, j) => dot.classList.toggle("at", j === at && d.dataset.group === group)));
    const first = tips[at] + 1;
    const tip = $("tip");
    // Bids that got in show how much they paid over the price; the lowest of them is marked "cheapest".
    const ins = bids.map((b) => b[at]).filter((v) => v >= need[at]);
    const best = ins.length ? Math.min(...ins) : null;
    const over = (v) => el("span", { className: "over" }, v >= need[at] ? `+${rate(v - need[at])}` : "");
    tip.replaceChildren(
      el("p", { className: "muted" }, tab.k === 1 ? `Block ${whole(first)}` : `Blocks ${whole(first)} to ${whole(first + tab.k - 1)}`),
      el("p", {}, tab.k === 1 ? "Price that got in" : "Lowest price that got in", el("b", {}, rate(need[at])),
        el("span", { className: "over" }, "over")),
      ...order.map((s, r) => {
        const v = bids[r][at];
        return el("p", {}, mark(v >= need[at]), s.name, ...(v === best ? [el("span", { className: "best" }, "cheapest")] : []),
          el("b", {}, rate(v)), over(v));
      }));
    tip.hidden = false;
    const dot = dots.children[at].getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    const right = dot.right + 12 + w <= innerWidth - 8;
    tip.style.left = `${Math.max(8, right ? dot.right + 12 : dot.left - 12 - w)}px`;
    tip.style.top = `${Math.max(8, Math.min(innerHeight - h - 8, dot.top - h / 2))}px`;
  };
  const nearest = (e, dots) => {
    const a = dots.children[0].getBoundingClientRect(), b = dots.children[1]?.getBoundingClientRect();
    return Math.round((e.clientX - a.left - a.width / 2) / (b ? b.left - a.left : 1));
  };
  rows.forEach((dots) => {
    const trail = dots.parentElement;
    trail.onpointermove = trail.onpointerdown = (e) => show(nearest(e, dots), dots);
    dots.onfocus = () => show(at ?? last, dots);
    dots.onblur = hide;
    dots.onkeydown = (e) => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (move) { e.preventDefault(); show((at ?? last) + move, dots); }
      if (e.key === "Escape") hide();
    };
  });
  $("record").onpointerleave = hide;
  hide();
}

function renderHorizons() {
  $("horizons").replaceChildren(...state.data.tabs.map((t) => {
    const b = el("button", { type: "button" }, t.label);
    b.setAttribute("aria-pressed", t.id === state.horizon);
    b.onclick = () => { state.horizon = t.id; render(); };
    return b;
  }));
}

function renderServices(tab) {
  $("services").replaceChildren(...tab.services.map((s) => {
    const name = el("th", { scope: "row" }, s.name, el("span", {}, s.detail));
    const row = el("tr", { className: s.ours ? "ours" : "" }, name, el("td", { className: "num" }, rate(s.quote)));
    // Recorded services started later than the others, so they show our score on the same blocks, once there are enough.
    if (s.ours_there && s.scored < FEW) row.append(el("td", { className: "num none", colSpan: 2 }, s.scored ? `${s.scored} of ${FEW} blocks so far` : "Not scored yet"));
    else if (s.ours_there) row.append(
      el("td", { className: "num" }, percent(s), el("span", {}, `ours ${percent(s.ours_there)}`)),
      el("td", { className: "num" }, avgRate(s), el("span", {}, `ours ${avgRate(s.ours_there)}`)));
    else if (s.scored) row.append(el("td", { className: "num" }, percent(s)), el("td", { className: "num" }, avgRate(s)));
    else row.append(el("td", { className: "num none", colSpan: 2 }, "Not scored yet"));
    return row;
  }));
  const n = tab.services.find((s) => s.ours).scored;
  const apart = tab.services.filter((s) => s.ours_there?.scored >= FEW);
  $("scored").textContent = scoredNote(n) + (apart.length
    ? ` ${apart.map((s) => `${s.name}: ${whole(s.scored)} blocks`).join(", ")}, with our score on those same blocks under it.` : "");
  $("rule").textContent = "Every service is asked right after a block arrives. " + (tab.k === 1
    ? "Its quote is on time if it was at least the entry price of the next block."
    : `Its quote is on time if it was at least the entry price of one of the next ${tab.k} blocks.`);
}

function renderChart(tab) {
  const ours = tab.services.find((s) => s.ours);
  // Competitors in the table's order, so a service keeps its colour whatever the numbers do.
  const rivals = tab.services.filter((s) => !s.ours && tab.history.bids[s.id]).map((s, i) => ({ ...s, color: `--rival-${i + 1}` }));
  const hidden = (state.hidden[tab.id] ??= new Set());

  // The main view shows the same blocks as its dots. Details: about 14px per block, at most 48 blocks.
  const W = $("chart").clientWidth, narrow = W < 520;
  const H = narrow ? 280 : 320, left = 30, right = 40, top = 20, bottom = 48;
  const most = state.tab === "more" ? Math.min(48, Math.floor((W - left - right) / (narrow ? 12 : 14))) : DOTS + 1;
  const n = Math.max(1, Math.min(tab.history.tips.length + 1, most));
  // The last column is now: everyone's current quote, before its block's entry price is known.
  const cut = (v) => (n > 1 ? v.slice(-(n - 1)) : []);
  const tips = [...cut(tab.history.tips), state.data.tip.height], need = [...cut(tab.history.needed), NaN];
  const series = [...rivals, ours].map((s) => ({ ...s, v: [...cut(tab.history.bids[s.id]), s.quote] }));
  const mine = series.at(-1);
  const late = (v, i) => v < need[i];   // false while the entry price is unknown
  $("chart-title").textContent = n > 2 ? `Last ${n - 1} blocks and now` : n > 1 ? "Last block and now" : "Now";

  const key = (cls, color) => { const k = el("i", { className: `key ${cls}` }); if (color) k.style.color = `var(${color})`; return k; };
  const focus = (id) => {   // one competitor stands out while its legend entry is hovered or focused
    $("chart").classList.toggle("focus", !!id);
    $("chart").querySelectorAll(".series").forEach((g) => g.classList.toggle("on", g.dataset.id === id));
  };
  $("legend").replaceChildren(
    el("span", {}, key("line thick", "--ours"), ours.name),
    ...rivals.map((s) => {
      const b = el("button", { type: "button", title: `Show or hide ${s.name}` }, key("line", s.color), s.name);
      b.dataset.id = s.id;
      b.setAttribute("aria-pressed", !hidden.has(s.id));
      b.onclick = () => {
        hidden.has(s.id) ? hidden.delete(s.id) : hidden.add(s.id);
        renderChart(tab);
        if (document.activeElement === document.body) $("legend").querySelector(`[data-id="${s.id}"]`).focus();
      };
      b.onpointerenter = b.onfocus = () => !hidden.has(s.id) && focus(s.id);
      b.onpointerleave = b.onblur = () => focus(null);
      return b;
    }),
    el("span", {}, key("ok"), "On time"),
    el("span", {}, key("miss"), "Too low"),
    el("span", {}, key("zone"), tab.k === 1 ? "Entry price" : `Lowest entry price of the next ${tab.k}`));

  // Log scale: entry prices jump between about 0.1 and 1 sat/vB, and both levels matter.
  const all = [...need.filter(Number.isFinite), ...mine.v, ...series.filter((s) => !hidden.has(s.id)).flatMap((s) => s.v)].filter((v) => v > 0);
  const lo = Math.log(Math.min(...all) * 0.8), hi = Math.log(Math.max(...all) * 1.2);
  const step = (W - left - right) / n;
  const x = (i) => left + step * (i + 0.5);
  const y = (v) => top + (H - top - bottom) * (1 - (Math.log(v) - lo) / (hi - lo));
  const base = H - bottom;
  // A step line with softly rounded corners: one level per block, held until the next.
  // Only the current quote can be missing; the line then ends a block earlier.
  const stairs = (quotes) => {
    const vals = quotes.at(-1) == null ? quotes.slice(0, -1) : quotes;
    if (!vals.length) return "";
    let d = `M${left},${y(vals[0])}`;
    vals.forEach((v, i) => {
      const edge = left + step * (i + 1), here = y(v);
      if (i === vals.length - 1) { d += `H${edge}`; return; }
      const next = y(vals[i + 1]), dy = next - here;
      if (Math.abs(dy) < 0.5) return;
      const r = Math.min(3, Math.abs(dy) / 2, step / 2), sy = Math.sign(dy);
      d += `H${edge - r}Q${edge},${here} ${edge},${here + sy * r}V${next - sy * r}Q${edge},${next} ${edge + r},${next}`;
    });
    return d;
  };

  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", tabindex: 0,
    "aria-label": `${ours.name} and ${rivals.map((s) => s.name).join(", ")} against the entry price, last ${n} blocks, in sat/vB. Arrow keys step through the blocks; the table below the chart has the same numbers.` });
  const text = (x, y, s, attrs = {}) => { const t = svg("text", { x, y, ...attrs }); t.textContent = s; root.append(t); };
  for (const v of [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500].filter((v) => Math.log(v) > lo && Math.log(v) < hi)) {
    root.append(svg("line", { class: "grid", x1: left, x2: W - right, y1: y(v), y2: y(v) }));
    text(left - 10, y(v) + 4, v, { "text-anchor": "end" });
  }
  text(left - 10, top - 8, "sat/vB", { "text-anchor": "start", x: 0 });
  const band = svg("rect", { class: "band", y: top - 4, height: base - top + 4, width: step, rx: 3, visibility: "hidden" });
  root.append(band);
  if (n > 1) {
    const path = stairs(need.slice(0, -1));
    root.append(svg("path", { class: "zone-fill", d: `${path}V${base}H${left}Z` }));
    root.append(svg("path", { class: "zone-line", d: path }));
  }
  text(left, H - 8, `Block ${whole(tips[0] + 1)}`);
  root.append(svg("line", { class: "grid", x1: left + step * (n - 1), x2: left + step * (n - 1), y1: top, y2: base }));
  text(x(n - 1), H - 8, "Now", { "text-anchor": "middle", class: "end-x" });
  for (const s of series.slice(0, -1).filter((s) => !hidden.has(s.id))) {
    const g = svg("g", { class: "series rival", "data-id": s.id });
    g.append(svg("path", { d: stairs(s.v), stroke: `var(${s.color})` }));
    root.append(g);
  }
  const g = svg("g", { class: "series ours", "data-id": ours.id });
  g.append(svg("path", { d: stairs(mine.v) }));
  mine.v.forEach((v, i) => late(v, i) && g.append(svg("circle", { class: "late", cx: x(i), cy: y(v), r: 3.5 })));
  root.append(g);
  // One mark per block under the plot: a green dot when our bid got in, a red cross when it was too low.
  const row = base + 14, c = 3;
  const marks = svg("g", { class: "results" });
  mine.v.slice(0, -1).forEach((v, i) => marks.append(late(v, i)
    ? svg("path", { class: "miss", d: `M${x(i) - c},${row - c}L${x(i) + c},${row + c}M${x(i) + c},${row - c}L${x(i) - c},${row + c}` })
    : svg("circle", { class: "ok", cx: x(i), cy: row, r: c })));
  root.append(marks);
  // The latest bid is the one that matters now: a larger dot, named with its value.
  const last = mine.v.at(-1);
  if (last != null) {
    g.append(svg("circle", { class: "now", cx: x(n - 1), cy: y(last), r: 5.5 }));
    text(x(n - 1) + 10, y(last) + 4, rate(last), { class: "end" });
  }

  // Hover, touch and arrow keys all show the same readout.
  let at = null;
  const show = (i) => {
    at = Math.min(n - 1, Math.max(0, i));
    band.setAttribute("x", left + step * at); band.setAttribute("visibility", "visible");
    const line = (k, name, v) => el("p", {}, k, name + (late(v, at) ? " (too low)" : ""), el("b", {}, rate(v)));
    const now = at === n - 1;
    const tip = $("tip");
    tip.replaceChildren(
      el("p", { className: "muted" }, now ? "Now: quotes for the coming block" : tab.k === 1 ? `Block ${whole(tips[at] + 1)}`
        : `Blocks ${whole(tips[at] + 1)} to ${whole(tips[at] + tab.k)}`),
      el("p", {}, key("zone"), "Entry price", el("b", {}, now ? "not known yet" : rate(need[at]))),
      line(key("line thick", "--ours"), ours.name, mine.v[at]),
      ...(now ? [] : [late(mine.v[at], at) ? el("p", { className: "verdict" }, key("miss"), "We bid too low")
        : el("p", { className: "verdict" }, key("ok"), "We got in")]),
      ...series.slice(0, -1).filter((s) => !hidden.has(s.id)).map((s) => line(key("line", s.color), s.name, s.v[at])));
    tip.hidden = false;
    const box = root.getBoundingClientRect(), px = box.left + x(at), w = tip.offsetWidth;
    tip.style.left = `${Math.max(8, px + 12 + w > innerWidth - 8 ? px - 12 - w : px + 12)}px`;
    tip.style.top = `${Math.max(8, box.top + top)}px`;
  };
  const hide = () => { at = null; $("tip").hidden = true; band.setAttribute("visibility", "hidden"); };
  const point = (e) => show(Math.floor((e.clientX - root.getBoundingClientRect().left - left) / step));
  root.onpointermove = point;
  root.onpointerdown = point;
  root.onpointerleave = hide;
  root.onblur = hide;
  root.onkeydown = (e) => {
    const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (move) { e.preventDefault(); show(at === null ? n - 1 : at + move); }
    if (e.key === "Escape") hide();
  };
  hide();
  $("chart").replaceChildren(root);
  focus(null);

  const cell = (v, i) => el("td", {}, rate(v) + (late(v, i) ? " (too low)" : ""));
  $("chart-table").replaceChildren(
    el("thead", {}, el("tr", {}, ...[tab.k === 1 ? "Block" : "First block", "Entry price", ...series.map((s) => s.name).reverse()]
      .map((h) => el("th", { scope: "col" }, h)))),
    el("tbody", {}, ...tips.map((h, i) => el("tr", {}, el("td", {}, i === n - 1 ? "Now" : whole(h + 1)),
      el("td", {}, i === n - 1 ? "not known yet" : rate(need[i])),
      ...[...series].reverse().map((s) => cell(s.v[i], i)))).reverse()));
}

const currentTab = () => state.data.tabs.find((t) => t.id === state.horizon);

function select(id) {
  state.tab = id;
  if (id !== "more") state.horizon = id;
  history.replaceState(null, "", `#${id}`);
  render();
}

function render() {
  state.stale = isStale();
  $("board").classList.toggle("stale", state.stale);
  renderStatus();
  renderTabs();
  const more = state.tab === "more";
  $("pay").hidden = more;
  $("more").hidden = !more;
  $(more ? "horizons" : "record").after($("plot"));   // one chart, shown in either view
  if (more) {
    $("plot").hidden = false;
    renderHorizons();
    renderChart(currentTab());
    renderServices(currentTab());
  } else renderPay(currentTab());
}

// A new block, or going out of date, redraws the board; otherwise only the "min ago" moves. A failed check keeps what
// is shown, which then goes out of date by itself. A page nobody is looking at doesn't ask.
async function refresh() {
  if (document.hidden) return;
  const before = state.data.generated_at;
  try {
    state.data = await load();
  } catch (e) {
    console.warn(e);
  }
  if (state.data.generated_at !== before || isStale() !== state.stale) render();
  else renderStatus();
}

try {
  state.data = await load();
  const wanted = location.hash.slice(1);
  state.tab = (views().find((t) => t.id === wanted) ?? views()[0]).id;
  state.horizon = state.tab === "more" ? state.data.tabs[0].id : state.tab;
  $("board").hidden = false;
  $("visual").querySelectorAll("button").forEach((b) => { b.onclick = () => { state.visual = b.dataset.visual; render(); }; });
  render();
  let width = $("chart").clientWidth;
  addEventListener("resize", () => {
    if ($("chart").clientWidth !== width) { width = $("chart").clientWidth; if (!$("plot").hidden) renderChart(currentTab()); }
  });
  addEventListener("scroll", () => { $("tip").hidden = true; }, { passive: true });
  if (!state.data.sample) {
    setInterval(refresh, REFRESH_MS);
    document.addEventListener("visibilitychange", refresh);
  }
} catch (e) {
  console.error(e);
  $("board").hidden = true;
  $("status").textContent = "The fee data didn’t load. Try reloading the page.";
}
