"""Compile the HLS kernel as C++ and run it on fresh vectors.

The build fails unless every case passes and is bit-exact with golden/kernel_model.py.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    shutil.which("make") is None or (shutil.which("clang++") is None and shutil.which("g++") is None),
    reason="needs make and a C++ compiler",
)


@pytest.mark.parametrize("nf", [1, 8, 16])
def test_csim_bit_exact(tmp_path, nf):
    # The two larger cases are covered by `make csim`.
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/gen_vectors.py"), "fcc500", "dilute", "boundary2",
         "--out", str(tmp_path)],
        check=True, capture_output=True,
    )
    proc = subprocess.run(
        ["make", "-C", str(ROOT / "hls"), "run", f"NF={nf}", f"VECTORS={tmp_path}"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("bit-exact vs model_force.bin") == 3, proc.stdout
