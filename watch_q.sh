#!/usr/bin/env bash
# watch_q.sh LOG DONE_REGEX : exit when LOG matches, the queue stops, the driver fails 3 times in this run, or nothing is written for 40 min
log=$1; re=$2; lim=${3:-2}; n0=$(grep -c "=== driver error" $log 2>/dev/null); n0=${n0:-0}
while :; do
  grep -qE "$re" $log 2>/dev/null && { echo "DONE: $re"; grep -E "$re" $log | cut -c1-400; break; }
  tail -n 3 stripe_q4.log | grep -q "QUEUE STOPPED" && { echo "QUEUE STOPPED"; tail -n 5 stripe_q4.log; break; }
  n=$(grep -c "=== driver error" $log 2>/dev/null); [ $(( ${n:-0} - n0 )) -ge $lim ] && { echo "REPEATED DRIVER ERRORS: $n"; break; }
  new=$(find runs stripe_q4.log -newermt "-40 minutes" -type f | head -1); [ -z "$new" ] && { echo "STALL: nothing written for 40 min"; break; }
  sleep 60
done; date
