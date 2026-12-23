#!/usr/bin/env bash
# Ubuntu 24.04 system CPython: the sandbox mounts /usr/lib, not the tool cache.
set -euo pipefail
source /etc/os-release
echo "$PRETTY_NAME"
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(uname -m) == x86_64 ]]
sudo apt-get update
sudo apt-get install -y --no-install-recommends python3.12-venv libevent-2.1-7t64

# Extract the binaries without installing or starting a public Tor service.
tools=$(mktemp -d "$RUNNER_TEMP/pu-tools.XXXXXXXX")
(
    cd "$tools"
    apt-get download tor
    dpkg-deb -x tor_*.deb .
    usr/bin/tor --version
    test -x usr/bin/tor-gencert
)
echo "$tools/usr/bin" >> "$GITHUB_PATH"

/usr/bin/python3.12 -m venv "$tools/venv"
source "$tools/venv/bin/activate"
echo "$VIRTUAL_ENV/bin" >> "$GITHUB_PATH"
python3 -VV
python3 -c 'import sys; sys.exit(sys.version_info[:3] != (3, 12, 3))'
python3 -m pip install --only-binary=:all: pip==26.3.1
python3 -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
python3 -m pip install --only-binary=:all: --no-deps -r ci/requirements.txt
python3 -m pip check
python3 -m pip list
python3 -c 'import torch; print("CPU suite; CUDA available to PyTorch:", torch.cuda.is_available(), "; GPU execution: NOT TESTED")'
