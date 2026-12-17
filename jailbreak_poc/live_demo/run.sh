#!/bin/bash
# Live demo: one monitored model server per model, and the web page in front of them.
# Usage: run.sh start [auto|cpu|<GPU number>] | web (page only) | stop | status     Page: http://127.0.0.1:8200
cd "$(dirname "$0")" || exit 1
PY=../mi_venv/bin/python; mkdir -p logs
alive() { [ -f "logs/$1.pid" ] && grep -qs live_demo_server "/proc/$(cat "logs/$1.pid")/environ"; }
start() { # name, command...
  local n=$1; shift
  if alive "$n"; then echo "$n already runs"; return; fi
  LIVE_DEMO=live_demo_server nohup setsid "$@" > "logs/$n.log" 2>&1 < /dev/null & echo $! > "logs/$n.pid"
}
case $1 in
  start)
    start domyn-edge $PY -W ignore model_server.py domyn-edge --device "${2:-auto}"
    for _ in $(seq 100); do grep -qs "ready on" logs/domyn-edge.log && break; alive domyn-edge || break; sleep 2; done   # one after the other: both look for a free GPU
    start qwen2.5-1.5b $PY -W ignore model_server.py qwen2.5-1.5b --device "${2:-auto}"
    for _ in $(seq 100); do grep -qs "ready on" logs/qwen2.5-1.5b.log && break; alive qwen2.5-1.5b || break; sleep 2; done
    start web $PY web.py; sleep 2; exec bash "$(basename "$0")" status ;;
  web) start web $PY web.py; sleep 1; alive web && echo "page: http://127.0.0.1:8200" ;;
  stop) for n in web qwen2.5-1.5b domyn-edge; do alive $n && kill "$(cat logs/$n.pid)" && echo "stopped $n"; rm -f logs/$n.pid; done ;;
  status) for n in domyn-edge qwen2.5-1.5b web; do if alive $n; then echo "$n runs. $(grep -hs "ready on\|using the CPU" logs/$n.log | paste -sd' ')"; else echo "$n is not running, see live_demo/logs/$n.log"; fi; done ;;
  *) sed -n 2,3p "$(basename "$0")" ;;
esac
