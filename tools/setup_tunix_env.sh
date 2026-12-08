#!/bin/sh
# Creates .venv-tunix: a second local environment for the Part 3 (Tunix) notebooks.
# The main .venv has a JAX that is too new for google-tunix 0.1.8 (needs jax<0.11.1).
#
# Tunix has no macOS wheel, so pip builds three small C++ extensions. With only the
# Command Line Tools installed, clang does not find the libc++ headers on its own
# ("fatal error: 'cstddef' file not found"); passing the SDK's header directory fixes it.
#
# Usage: sh tools/setup_tunix_env.sh
set -eu
cd "$(dirname "$0")/.."

VENV="${TUNIX_VENV:-$PWD/.venv-tunix}"       # set TUNIX_VENV to build it somewhere else
if [ ! -d "$VENV" ]; then
  uv venv --python 3.12 "$VENV"
fi
if [ "$(uname)" = "Darwin" ]; then
  SDKROOT="$(xcrun --show-sdk-path)"
  export SDKROOT
  export CXXFLAGS="-isystem $SDKROOT/usr/include/c++/v1"
fi
VIRTUAL_ENV="$VENV" uv pip install \
  "google-tunix==0.1.8" "jax>=0.6.0,!=0.7.2,<0.11.1" \
  matplotlib jupyterlab nbconvert nbformat ipykernel jupytext

echo "Done. Smoke-run a Tunix notebook with:"
echo "  .venv-tunix/bin/python tools/build_notebooks.py --run 12"
