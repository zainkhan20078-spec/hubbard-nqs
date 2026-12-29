#!/usr/bin/env bash
# watch_q6.sh LOG DONE_REGEX LIMIT : like watch_q.sh, for the gentle queue
log=$1; re=$2; lim=${3:-5}; n0=$(grep -c "=== driver error" $log 2>/dev/null); n0=${n0:-0}
while :; do
  grep -qE "$re" $log 2>/dev/null && { echo "DONE: $re"; grep -E "$re" $log | cut -c1-400; break; }
  tail -n 3 stripe_q6.log | grep -qE "QUEUE STOPPED" && { echo "QUEUE STOPPED"; tail -n 5 stripe_q6.log; break; }
  n=$(grep -c "=== driver error" $log 2>/dev/null); [ $(( ${n:-0} - n0 )) -ge $lim ] && { echo "REPEATED DRIVER ERRORS: $n"; break; }
  new=$(find runs stripe_q6.log -newermt "-45 minutes" -type f | head -1); [ -z "$new" ] && { echo "STALL: nothing written for 45 min"; break; }
  sleep 60
done; date
