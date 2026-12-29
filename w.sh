#!/usr/bin/env bash
# Run a command inside nqs_env:  ./w.sh python foo.py
source "$HOME/nqs_env/bin/activate"
exec "$@"
