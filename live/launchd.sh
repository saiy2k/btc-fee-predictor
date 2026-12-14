#!/bin/sh
# Run the collector and the retrain loop as macOS login agents, so the race comes back after a restart.
# launchd starts live/keepalive.sh for each at login (and at install), and starts it again if it exits;
# keepalive.sh restarts the Python process itself, as before. The agents run only while the user is
# logged in: after a restart they start at the next login.
#
#   live/launchd.sh install     # refuses while a hand-started keepalive.sh runs: stop that first
#   live/launchd.sh status
#   live/launchd.sh uninstall   # after the race: stops both and removes the agents
set -eu
cd "$(dirname "$0")/.."
ROOT=$(pwd)
AGENTS="$HOME/Library/LaunchAgents"
DOMAIN="gui/$(id -u)"
UV=$(command -v uv)
JOBS="collector retrain"

plist() {  # $1: collector | retrain. The collector bids against the clock, so it runs unthrottled.
  case "$1" in collector) ptype=Interactive ;; *) ptype=Standard ;; esac
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.fee-race.$1</string>
  <key>ProgramArguments</key>
  <array><string>/bin/sh</string><string>$ROOT/live/keepalive.sh</string><string>$1</string></array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$(dirname "$UV"):/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ProcessType</key><string>$ptype</string>
  <key>StandardOutPath</key><string>$ROOT/logs/launchd-$1.log</string>
  <key>StandardErrorPath</key><string>$ROOT/logs/launchd-$1.log</string>
</dict>
</plist>
EOF
}

case "${1:-}" in
  install)
    for j in $JOBS; do
      if pgrep -f "keepalive.sh $j" >/dev/null; then
        echo "keepalive.sh $j is already running (pgrep -fl keepalive.sh); stop it before installing" >&2
        exit 1
      fi
    done
    mkdir -p "$AGENTS" logs
    for j in $JOBS; do
      plist "$j" > "$AGENTS/local.fee-race.$j.plist"
      plutil -lint "$AGENTS/local.fee-race.$j.plist" >/dev/null
      launchctl bootstrap "$DOMAIN" "$AGENTS/local.fee-race.$j.plist"
      echo "installed and started local.fee-race.$j"
    done ;;
  uninstall)
    for j in $JOBS; do
      launchctl bootout "$DOMAIN/local.fee-race.$j" 2>/dev/null || true
      rm -f "$AGENTS/local.fee-race.$j.plist"
      echo "removed local.fee-race.$j"
    done ;;
  status)
    for j in $JOBS; do
      echo "local.fee-race.$j:"
      launchctl print "$DOMAIN/local.fee-race.$j" 2>/dev/null | grep -E "^\s+(state|pid|runs|last exit code) =" || echo "  not loaded"
    done ;;
  *) echo "usage: $0 install|status|uninstall" >&2; exit 2 ;;
esac
