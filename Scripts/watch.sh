#!/bin/bash
# Live progress for whatever is currently running.
#   ./Scripts/watch.sh          -> newest log in Logs/ (falls back to /tmp)
#   ./Scripts/watch.sh <name>   -> Logs/<name>.log
cd "$(dirname "$0")/.."
if [ -n "$1" ]; then
  LOG="Logs/$1.log"
else
  LOG=$(ls -t Logs/*.log 2>/dev/null | head -1)
  [ -z "$LOG" ] && LOG=$(ls -t /tmp/*.log 2>/dev/null | head -1)
fi
[ -z "$LOG" ] || [ ! -e "$LOG" ] && { echo "no log found; pass a name or check Logs/"; exit 1; }
echo "watching $LOG   (ctrl-C to stop)"
tail -f "$LOG" | grep --line-buffered -vE "telemetry|TOKENIZERS|tokenizers|Avoid using|Explicitly set|^$"
