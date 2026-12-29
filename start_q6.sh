#!/usr/bin/env bash
trap '' HUP PIPE
exec setsid bash ./stripe_q6.sh < /dev/null >> stripe_q6.log 2>&1
