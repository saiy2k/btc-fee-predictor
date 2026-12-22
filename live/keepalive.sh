#!/bin/sh
# Run a live process for ever, restarting it if it exits: a crash in the frozen race would lose blocks.
#
#   nohup live/keepalive.sh collector >/dev/null 2>&1 &
#   nohup live/keepalive.sh retrain >/dev/null 2>&1 &
#   nohup live/keepalive.sh quotes >/dev/null 2>&1 &    # records what other fee services quote at each block
#   nohup live/keepalive.sh board >/dev/null 2>&1 &     # rebuilds the fee page's data on each new block and publishes it
#
# Normally launchd runs all of them as login agents instead (live/launchd.sh), so they also survive a restart.
cd "$(dirname "$0")/.." || exit 1
case "$1" in
  collector) cmd="uv run python -m live.collector"; log=live/collector.log ;;
  retrain)   cmd="uv run python -m live.retrain_loop --hours 6"; log=logs/retrain.log ;;
  quotes)    cmd="uv run python -m live.quotes"; log=logs/quotes.log ;;
  board)     cmd="python3 -u web/tools/board.py --watch --publish"; log=logs/board.log ;;
  *) echo "usage: $0 collector|retrain|quotes|board" >&2; exit 2 ;;
esac
while true; do
  $cmd >> "$log" 2>&1
  echo "--- $1 exited with code $?; restarting in 10 s, $(date -u) ---" >> "$log"
  sleep 10
done
