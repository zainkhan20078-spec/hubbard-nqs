#!/usr/bin/env bash
# Creates ~/nqs_env inside WSL2 Ubuntu (ext4, not /mnt/c: far faster imports).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
uv --version
[ -d "$HOME/nqs_env" ] || uv venv --python 3.12 "$HOME/nqs_env"
source "$HOME/nqs_env/bin/activate"
# jax 0.12.2 removed a private symbol that flax 0.12.12 (latest) imports -> pin 0.12.1
uv pip install "jax[cuda12]==0.12.1" "netket==3.23.0" "flax==0.12.12" optax matplotlib scipy numba
uv pip freeze > requirements.lock.txt
grep -iE '^(jax|jaxlib|netket|optax|flax|numpy|scipy|numba|matplotlib)==' requirements.lock.txt
