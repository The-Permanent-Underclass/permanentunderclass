"""The split fixtures need both executables even when run in isolation."""

from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope='session', autouse=True)
def build_worker_binaries():
    # `cargo build --example precision` builds the libraries, not their CLIs.
    # Use the same Cargo target directory as the module fixtures.
    subprocess.run(['cargo', 'build', '-p', 'pu-shards', '-p', 'pu-supervisor', '--bins'],
                   cwd=Path(__file__).resolve().parents[3], check=True)
