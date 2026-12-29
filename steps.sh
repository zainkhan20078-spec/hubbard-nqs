tail -n ${2:-6} $1/log.jsonl | sed -E 's/.*"step": ([0-9]+).*"e": ([-0-9.]+).*"dt": ([0-9.]+).*/step \1 e \2 dt \3/'
