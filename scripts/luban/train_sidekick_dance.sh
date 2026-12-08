#!/usr/bin/env bash
# Luban single-node entry for sidekick-reference training.
#
# The platform mounts the ofs-llm-data dataset at /nfs/dataset-ofs-llm-ssd,
# while the repo, its uv venv and the uv-managed CPython were created on the
# development pod under /nfs/ofs-llm-ssd. Recreate that alias first (the
# platform's jobs have sudo; see the shared any.sh pattern), then run the
# prebuilt venv directly — the job needs no network, no uv and no conda.
set -euo pipefail

if [ ! -e /nfs/ofs-llm-ssd ] && [ -d /nfs/dataset-ofs-llm-ssd ]; then
    sudo ln -s /nfs/dataset-ofs-llm-ssd /nfs/ofs-llm-ssd
fi

REPO=/nfs/ofs-llm-ssd/user/zikunchen/workspace/microduck_rl
PYTHON=/nfs/ofs-llm-ssd/user/zikunchen/venvs/microduck_rl/bin/python

cd "$REPO"
exec "$PYTHON" scripts/train_sidekick_dance.py "$@"
