ps -eo pid,ppid,stat,wchan:20,etime,time,pcpu,rss,args | grep -E "python|keep|stripe" | grep -v grep | cut -c1-170
