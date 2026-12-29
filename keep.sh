#!/usr/bin/env bash
# keep.sh LOG python ... : run through w.sh; if (and only if) the graphics driver failed, rerun. The trainer resumes from its last checkpoint.
log=$1; shift
for i in $(seq 30); do
  echo "=== attempt $i $(date '+%F %T')" >> "$log"; n=$(wc -l < "$log")
  ./w.sh "$@" >> "$log" 2>&1; rc=$?
  [ $rc = 0 ] && exit 0
  tail -n +$n "$log" | grep -qE "CUDA_ERROR|CUDA error|CUDA_ERROR_NO_DEVICE|no CUDA-capable|INTERNAL: " || { echo "=== rc=$rc, not a driver error: stopping" >> "$log"; exit $rc; }
  echo "=== driver error (rc=$rc), retrying from checkpoint" >> "$log"; sleep 30
done
exit 1
