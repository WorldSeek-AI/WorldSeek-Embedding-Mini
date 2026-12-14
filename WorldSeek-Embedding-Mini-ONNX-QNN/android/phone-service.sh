#!/system/bin/sh
set -eu
cd "$(dirname "$0")"
root=$(pwd -P)
pidfile="$root/phone-service.pid"
logfile="$root/phone-service.log"

running() {
    [ -s "$pidfile" ] || return 1
    pid=$(cat "$pidfile")
    case "$pid" in ''|*[!0-9]*) return 1 ;; esac
    [ "$(readlink "/proc/$pid/exe" 2>/dev/null)" = "$root/worldseek-server" ]
}

case "${1:-status}" in
  start)
    if running; then echo "Already running (PID $pid)"; exit 0; fi
    rm -f "$pidfile"
    nohup "$root/worldseek-server" --listen "${LISTEN_ADDR:-0.0.0.0:8081}" </dev/null >"$logfile" 2>&1 &
    child=$!
    sleep 1
    if ! kill -0 "$child" 2>/dev/null; then cat "$logfile" >&2; exit 1; fi
    echo "Starting (PID $child). Check ./phone-service.sh status"
    ;;
  status)
    if ! running; then echo 'Stopped'; test ! -s "$logfile" || tail -n 3 "$logfile"; exit 1; fi
    if grep -q '^READY ' "$logfile"; then
        grep '^READY ' "$logfile" | tail -n 1
    else
        echo "Loading (PID $pid)"
    fi
    ;;
  stop)
    if running; then
        children=$(ps -A -o PID,PPID | awk -v parent="$pid" '$2 == parent {print $1}')
        kill "$pid"
        for child in $children; do
            if [ "$(readlink "/proc/$child/exe" 2>/dev/null)" = "$root/qnn_embed" ]; then
                kill "$child" 2>/dev/null || true
            fi
        done
        echo "Stopping (PID $pid)"
    else
        echo 'Already stopped'
    fi
    ;;
  *) echo 'Usage: ./phone-service.sh start|status|stop' >&2; exit 2 ;;
esac
