#!/usr/bin/env bash
trap '' HUP PIPE
exec setsid bash ./stripe_q5.sh < /dev/null > stripe_q5.log 2>&1
