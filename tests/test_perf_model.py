"""The cycle model against RTL co-simulation, longest call (results/cosim_*.rpt)."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from gen_vectors import make_case  # noqa: E402

from golden.kernel_model import kernel_forces  # noqa: E402
from golden.perf_model import stage_cycles  # noqa: E402


@pytest.mark.parametrize("case, nf", [("fcc500", 8), ("fcc500", 16), ("fcc4000", 16)])
def test_model_within_one_percent_of_cosim(case, nf):
    report = (ROOT / f"results/cosim_{case}_nf{nf}.rpt").read_text()
    measured = int(re.search(r"Verilog\|\s*Pass\|(?:\s*\d+\|){2}\s*(\d+)\|", report).group(1))
    c = make_case(case)
    r = kernel_forces(c["pos"], c["L"], c["rc"])
    assert stage_cycles(r.stats, nf, r.cl.nc)["total"] == pytest.approx(measured, rel=0.01)
