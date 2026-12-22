#!/bin/sh
# Run the collector, the retrain loop, the quote recorder and the fee page's board builder as macOS login agents, so the race comes back after a restart.
# launchd starts live/keepalive.sh for each at login (and at install), and starts it again if it exits;
# keepalive.sh restarts the Python process itself, as before. Another agent backs up the bid record to
# Google Cloud Storage (live/backup.py) at login and every day at 06:30 local time. The agents run only
# while the user is logged in: after a restart they start at the next login.
#
#   live/launchd.sh install     # installs the agents not yet loaded; refuses while a hand-started keepalive.sh runs
#   live/launchd.sh status
#   live/launchd.sh uninstall   # stops all of them and removes the agents
set -eu
cd "$(dirname "$0")/.."
ROOT=$(pwd)
AGENTS="$HOME/Library/LaunchAgents"
DOMAIN="gui/$(id -u)"
UV=$(command -v uv)
JOBS="collector retrain quotes board backup"

plist() {  # $1: collector | retrain | quotes | board | backup. The collector bids against the clock, so it runs unthrottled.
  case "$1" in collector) ptype=Interactive ;; retrain|quotes) ptype=Standard ;; *) ptype=Background ;; esac
  if [ "$1" = backup ]; then
    program="<string>$UV</string><string>run</string><string>python</string><string>-m</string><string>live.backup</string>"
    when="<key>StartCalendarInterval</key><dict><key>Hour</key><integer>6</integer><key>Minute</key><integer>30</integer></dict>"
  else
    program="<string>/bin/sh</string><string>$ROOT/live/keepalive.sh</string><string>$1</string>"
    when="<key>KeepAlive</key><true/>"
  fi
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.fee-race.$1</string>
  <key>ProgramArguments</key>
  <array>$program</array>
  <key>WorkingDirectory</key><string>$ROOT</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$(dirname "$UV"):$HOME/google-cloud-sdk/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>RunAtLoad</key><true/>
  $when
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
      if ! launchctl print "$DOMAIN/local.fee-race.$j" >/dev/null 2>&1 && pgrep -f "keepalive.sh $j" >/dev/null; then
        echo "keepalive.sh $j is already running (pgrep -fl keepalive.sh); stop it before installing" >&2
        exit 1
      fi
    done
    mkdir -p "$AGENTS" logs
    for j in $JOBS; do
      if launchctl print "$DOMAIN/local.fee-race.$j" >/dev/null 2>&1; then
        echo "local.fee-race.$j is already installed"; continue
      fi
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
