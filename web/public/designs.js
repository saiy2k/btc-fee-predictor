// Five chart styles for the fee board, drawn from data/sample.json, to choose one for app.js.

const r = await fetch("data/sample.json");
const data = await r.json();
let tabId = data.tabs[0].id;

const NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  Object.assign(n, props);
  n.append(...kids);
  return n;
}
const rate = (v) => v.toFixed(2);

// Shared geometry: the last blocks plus a "now" column, on a log scale.
function frame(tab, W, H, pad) {
  const n = Math.min(tab.history.tips.length + 1, 48, Math.floor((W - pad.left - pad.right) / (W < 520 ? 12 : 14)));
  const cut = (v) => v.slice(-(n - 1));
  const ours = tab.services.find((s) => s.ours);
  const rivals = tab.services.filter((s) => !s.ours && tab.history.bids[s.id]).map((s, i) => ({ ...s, color: `var(--rival-${i + 1})` }));
  const need = [...cut(tab.history.needed), NaN];
  const val = (s) => [...cut(tab.history.bids[s.id]), s.quote];
  const mine = val(ours);
  rivals.forEach((s) => (s.v = val(s)));
  const all = [...need.filter(Number.isFinite), ...mine, ...rivals.flatMap((s) => s.v)];
  const lo = Math.log(Math.min(...all) * 0.8), hi = Math.log(Math.max(...all) * 1.15);
  const step = (W - pad.left - pad.right) / n;
  const x = (i) => pad.left + step * (i + 0.5);
  const y = (v) => pad.top + (H - pad.top - pad.bottom) * (1 - (Math.log(v) - lo) / (hi - lo));
  return { n, step, x, y, lo, hi, need, mine, ours, rivals, base: H - pad.bottom, firstTip: cut(tab.history.tips)[0] + 1 };
}

// Paths ------------------------------------------------------------------------------------------------
function stairs(f, vals, from = 0, radius = 3) {
  const left = (i) => f.x(i) - f.step / 2;
  let d = `M${left(from)},${f.y(vals[from])}`;
  for (let i = from; i < vals.length; i++) {
    const edge = left(i) + f.step, here = f.y(vals[i]);
    if (i === vals.length - 1 || !Number.isFinite(vals[i + 1])) { d += `H${edge}`; break; }
    const next = f.y(vals[i + 1]), dy = next - here;
    if (Math.abs(dy) < 0.5) continue;
    const r = Math.min(radius, Math.abs(dy) / 2, f.step / 2), sy = Math.sign(dy);
    d += radius ? `H${edge - r}Q${edge},${here} ${edge},${here + sy * r}V${next - sy * r}Q${edge},${next} ${edge + r},${next}`
      : `H${edge}V${next}`;
  }
  return d;
}
function straight(f, vals) {
  return vals.map((v, i) => `${i ? "L" : "M"}${f.x(i)},${f.y(v)}`).join("");
}
function smooth(f, vals) {   // monotone cubic: smooth, never overshoots a value
  const p = vals.map((v, i) => [f.x(i), f.y(v)]);
  const n = p.length, m = new Array(n).fill(0), d = [];
  for (let i = 0; i < n - 1; i++) d.push((p[i + 1][1] - p[i][1]) / (p[i + 1][0] - p[i][0]));
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2;
  let s = `M${p[0][0]},${p[0][1]}`;
  for (let i = 0; i < n - 1; i++) {
    const h = (p[i + 1][0] - p[i][0]) / 3;
    s += `C${p[i][0] + h},${p[i][1] + m[i] * h} ${p[i + 1][0] - h},${p[i + 1][1] - m[i + 1] * h} ${p[i + 1][0]},${p[i + 1][1]}`;
  }
  return s;
}

// Shared pieces -----------------------------------------------------------------------------------------
function axes(root, f, W, pad, { grid = "var(--line)", unit = true, nowLine = true } = {}) {
  const text = (x, y, s, a = {}) => { const t = svg("text", { x, y, ...a }); t.textContent = s; root.append(t); };
  for (const v of [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].filter((v) => Math.log(v) > f.lo && Math.log(v) < f.hi)) {
    root.append(svg("line", { x1: pad.left, x2: W - pad.right, y1: f.y(v), y2: f.y(v), stroke: grid }));
    text(pad.left - 10, f.y(v) + 4, v, { "text-anchor": "end" });
  }
  if (unit) text(0, pad.top - 8, "sat/vB");
  if (nowLine) {
    const xn = f.x(f.n - 1) - f.step / 2;
    root.append(svg("line", { x1: xn, x2: xn, y1: pad.top, y2: f.base, stroke: grid }));
  }
  text(pad.left, f.base + 22, `Block ${f.firstTip.toLocaleString("en")}`);
  text(f.x(f.n - 1), f.base + 22, "Now", { "text-anchor": "middle" });
}
function endLabel(root, f, color) {
  const v = f.mine.at(-1), cx = f.x(f.n - 1), cy = f.y(v);
  root.append(svg("circle", { cx, cy, r: 6, fill: "none", stroke: color, "stroke-width": 1.5, opacity: 0.45 }));
  root.append(svg("circle", { cx, cy, r: 3.5, fill: color }));
  const t = svg("text", { x: cx + 11, y: cy + 4, class: "end" });
  t.textContent = rate(v);
  root.append(t);
}
function lateMarks(root, f, color, surface = "var(--surface)") {
  f.mine.forEach((v, i) => {
    if (v < f.need[i]) root.append(svg("circle", { cx: f.x(i), cy: f.y(v), r: 3.25, fill: surface, stroke: color, "stroke-width": 1.5 }));
  });
}
function legend(items) {
  return el("div", { className: "legend" }, ...items.map(([kind, color, label]) => {
    const k = el("i", { className: `key ${kind}` });
    if (color) k.style.color = color;
    return el("span", {}, k, label);
  }));
}
const needLabel = (tab) => (tab.k === 1 ? "Entry price" : `Lowest entry price of the next ${tab.k}`);
const baseLegend = (f, tab, extra = []) => [["line", "var(--ours)", "Our model"],
  ...f.rivals.map((s) => ["line", s.color, s.name]), ...extra, ["zone", null, needLabel(tab)]];

// The five styles ---------------------------------------------------------------------------------------
const STYLES = [
  {
    name: "Steps",
    blurb: "Every quote holds until the next block, so every line is a staircase. Precise, a little busy.",
    draw(root, f, W, H, pad) {
      const zone = stairs(f, f.need, 0);
      root.append(svg("path", { d: `${zone}V${f.base}H${pad.left}Z`, fill: "var(--zone)" }));
      root.append(svg("path", { d: zone, fill: "none", stroke: "var(--zone-edge)" }));
      axes(root, f, W, pad);
      f.rivals.forEach((s) => root.append(svg("path", { d: stairs(f, s.v), fill: "none", stroke: s.color, "stroke-width": 1.5 })));
      root.append(svg("path", { d: stairs(f, f.mine), fill: "none", stroke: "var(--ours)", "stroke-width": 2.5, "stroke-linejoin": "round" }));
      lateMarks(root, f, "var(--ours)");
      endLabel(root, f, "var(--ours)");
    },
    legend: (f, tab) => baseLegend(f, tab, [["dot late", "var(--ours)", "Too low"]]),
  },
  {
    name: "Smooth",
    blurb: "Soft curves through each block's quote. Calm and modern; the exact block-to-block jumps are softened.",
    draw(root, f, W, H, pad) {
      const zone = stairs(f, f.need.slice(0, -1), 0, 0);
      root.append(svg("path", { d: `${zone}V${f.base}H${pad.left}Z`, fill: "var(--zone)" }));
      axes(root, f, W, pad);
      f.rivals.forEach((s) => root.append(svg("path", { d: smooth(f, s.v), fill: "none", stroke: s.color, "stroke-width": 1.5, opacity: 0.9 })));
      root.append(svg("path", { d: smooth(f, f.mine), fill: "none", stroke: "var(--ours)", "stroke-width": 3, "stroke-linecap": "round" }));
      lateMarks(root, f, "var(--ours)");
      endLabel(root, f, "var(--ours)");
    },
    legend: (f, tab) => baseLegend(f, tab, [["dot late", "var(--ours)", "Too low"]]),
  },
  {
    name: "Us against the field",
    blurb: "The other services become one warm band, from the cheapest quote to the dearest. Reads at a glance, and stays clean as more services join.",
    draw(root, f, W, H, pad) {
      const known = f.need.slice(0, -1);
      const zone = stairs(f, known, 0, 0);
      root.append(svg("path", { d: `${zone}V${f.base}H${pad.left}Z`, fill: "var(--zone)" }));
      axes(root, f, W, pad);
      const low = f.mine.map((_, i) => Math.min(...f.rivals.map((s) => s.v[i])));
      const high = f.mine.map((_, i) => Math.max(...f.rivals.map((s) => s.v[i])));
      const top = smooth(f, high);
      // the band: along the top left to right, then back along the bottom
      const back = [...low.keys()].reverse().map((i) => [f.x(i), f.y(low[i])]);
      root.append(svg("path", { d: `${top}L${back.map((p) => p.join(",")).join("L")}Z`, fill: "var(--rival-1)", opacity: 0.16 }));
      f.rivals.forEach((s) => root.append(svg("path", { d: smooth(f, s.v), fill: "none", stroke: s.color, "stroke-width": 1, opacity: 0.55 })));
      root.append(svg("path", { d: smooth(f, f.mine), fill: "none", stroke: "var(--ours)", "stroke-width": 3, "stroke-linecap": "round" }));
      lateMarks(root, f, "var(--ours)");
      endLabel(root, f, "var(--ours)");
    },
    legend: (f, tab) => [["line", "var(--ours)", "Our model"], ["zone field", null, `Other services (${f.rivals.map((s) => s.name).join(", ")})`],
      ["dot late", "var(--ours)", "Too low"], ["zone", null, needLabel(tab)]],
  },
  {
    name: "Columns",
    blurb: "Each block's entry price is a slim column; the quotes are straight lines across the tops. Feels like a bar chart of the blocks themselves.",
    draw(root, f, W, H, pad) {
      axes(root, f, W, pad);
      const w = Math.min(6, f.step * 0.45);
      f.need.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        const top = f.y(v);
        root.append(svg("rect", { x: f.x(i) - w / 2, y: top, width: w, height: f.base - top, rx: w / 2, fill: "var(--zone-bar)" }));
      });
      f.rivals.forEach((s) => root.append(svg("path", { d: straight(f, s.v), fill: "none", stroke: s.color, "stroke-width": 1.5, "stroke-linejoin": "round" })));
      root.append(svg("path", { d: straight(f, f.mine), fill: "none", stroke: "var(--ours)", "stroke-width": 2.5, "stroke-linejoin": "round" }));
      f.mine.forEach((v, i) => {
        const late = v < f.need[i];
        root.append(svg("circle", { cx: f.x(i), cy: f.y(v), r: 3, fill: late ? "var(--surface)" : "var(--ours)", stroke: late ? "var(--ours)" : "var(--surface)", "stroke-width": 1.5 }));
      });
      endLabel(root, f, "var(--ours)");
    },
    legend: (f, tab) => [["line", "var(--ours)", "Our model"], ...f.rivals.map((s) => ["line", s.color, s.name]),
      ["dot late", "var(--ours)", "Too low"], ["bar", null, needLabel(tab)]],
  },
  {
    name: "Night",
    blurb: "A dark panel in any theme, with a glowing line for our model. More of a trading-screen feel.",
    dark: true,
    draw(root, f, W, H, pad) {
      const defs = svg("defs");
      defs.innerHTML = `<linearGradient id="g-ours" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4f9bff" stop-opacity="0.28"/><stop offset="1" stop-color="#4f9bff" stop-opacity="0"/></linearGradient>
        <filter id="glow" x="-10%" y="-30%" width="120%" height="160%"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>`;
      root.append(defs);
      const known = f.need.slice(0, -1);
      const zone = stairs(f, known, 0, 0);
      root.append(svg("path", { d: `${zone}V${f.base}H${pad.left}Z`, fill: "#1b2028" }));
      axes(root, f, W, pad, { grid: "#232933" });
      const warm = ["#ff8a4c", "#ffc46b", "#ff6b8b", "#e0a070"];
      f.rivals.forEach((s, i) => root.append(svg("path", { d: smooth(f, s.v), fill: "none", stroke: warm[i % warm.length], "stroke-width": 1.5, opacity: 0.85 })));
      const line = smooth(f, f.mine);
      root.append(svg("path", { d: `${line}V${f.base}H${f.x(0)}Z`, fill: "url(#g-ours)" }));
      root.append(svg("path", { d: line, fill: "none", stroke: "#4f9bff", "stroke-width": 2.5, filter: "url(#glow)", "stroke-linecap": "round" }));
      lateMarks(root, f, "#4f9bff", "#0e1116");
      endLabel(root, f, "#4f9bff");
    },
    legend: (f, tab) => [["line", "#4f9bff", "Our model"], ...f.rivals.map((s, i) => ["line", ["#ff8a4c", "#ffc46b", "#ff6b8b", "#e0a070"][i], s.name]),
      ["dot late", "#4f9bff", "Too low"], ["zone dark-zone", null, needLabel(tab)]],
  },
];

function render() {
  const tab = data.tabs.find((t) => t.id === tabId);
  document.getElementById("tabs").replaceChildren(...data.tabs.map((t) => {
    const b = el("button", { type: "button", role: "tab", textContent: t.label });
    b.setAttribute("aria-selected", t.id === tabId);
    b.onclick = () => { tabId = t.id; render(); };
    return b;
  }));
  const host = document.getElementById("options");
  host.replaceChildren();
  STYLES.forEach((style, i) => {
    const box = el("section", { className: "option" });
    box.append(el("h2", {}, el("b", { textContent: `${i + 1}` }), style.name), el("p", { textContent: style.blurb }));
    host.append(box);
    const holder = style.dark ? el("div", { className: "night" }) : box;
    if (style.dark) box.append(holder);
    const W = (style.dark ? holder : box).clientWidth - (style.dark ? 40 : 0);
    const H = W < 520 ? 250 : 290, pad = { left: 30, right: 44, top: 22, bottom: 30 };
    const f = frame(tab, W, H, pad);
    holder.append(legend(style.legend(f, tab)));
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": `Style ${i + 1}: ${style.name}` });
    style.draw(root, f, W, H, pad);
    holder.append(root);
  });
}

render();
let width = innerWidth;
addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; render(); } });
