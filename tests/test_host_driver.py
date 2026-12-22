"""host/lj_accel.py against a simulated PYNQ and IP.

The fake IP sees only 32-bit register writes and buffer addresses, and runs the kernel
model on ap_start. This checks register names, float encoding, pointers and un-sorting.
"""

import struct
import sys
import types

import numpy as np
import pytest

from golden.kernel_model import kernel_forces, run_kernel
from golden.md import fcc_lattice

# Names as in results/csynth_nf16.rpt.
REG_NAMES = ["n", "nc", "scale", "rc2", "thr", "sigma2", "eps", "ecut",
             "posq_1", "posq_2", "cell_start_1", "cell_start_2", "force_r_1", "force_r_2"]


class FakeBuffer(np.ndarray):
    """np.ndarray plus the PynqBuffer methods the driver uses."""
    def flush(self):
        self.flushed = True

    def invalidate(self):
        pass

    def freebuffer(self):
        pass


class FakePynq:
    def __init__(self):
        self.buffers = {}            # physical address -> buffer
        self.next_addr = 0x1000_0000

    def allocate(self, shape, dtype):
        buf = np.zeros(shape, dtype=dtype).view(FakeBuffer)
        buf.device_address = self.next_addr
        self.buffers[self.next_addr] = buf
        self.next_addr += 0x10_0000
        return buf


class FakeIP:
    def __init__(self, pynq):
        self.pynq = pynq
        self.regs = {0x00: 0x4}      # ap_idle
        self.register_map = types.SimpleNamespace(
            **{name: types.SimpleNamespace(address=0x10 + 8 * k) for k, name in enumerate(REG_NAMES)})
        self.starts = 0

    def _get(self, name):
        return self.regs[getattr(self.register_map, name).address]

    def _get_f32(self, name):
        return np.float32(struct.unpack("<f", struct.pack("<I", self._get(name)))[0])

    def _addr(self, name):
        return self._get(name + "_1") | (self._get(name + "_2") << 32)

    def write(self, offset, value):
        assert 0 <= value < 2**32, "AXI-Lite registers are 32-bit"
        self.regs[offset] = value
        if offset == 0x00 and value & 1:
            self._run()

    def read(self, offset):
        return self.regs.get(offset, 0)

    def _run(self):
        bufs = self.pynq.buffers
        posq_buf, cs_buf, force_buf = (bufs[self._addr(k)] for k in ("posq", "cell_start", "force_r"))
        assert getattr(posq_buf, "flushed", False), "driver must flush inputs before start"
        n, nc = self._get("n"), self._get("nc")
        params = {k: self._get_f32(k) for k in ("scale", "rc2", "sigma2", "eps", "ecut")}
        params["thr"] = self._get("thr")
        out, _ = run_kernel(np.array(posq_buf[:n]), np.array(cs_buf[: nc**3 + 1]), nc, params)
        force_buf[:n] = out
        self.starts += 1
        self.regs[0x00] = 0x2 | 0x4  # ap_done | ap_idle


@pytest.fixture
def accel_cls(monkeypatch):
    fake = FakePynq()
    ip = FakeIP(fake)
    mod = types.ModuleType("pynq")
    mod.allocate = fake.allocate
    mod.Overlay = lambda bitfile: types.SimpleNamespace(lj_forces_0=ip)
    monkeypatch.setitem(sys.modules, "pynq", mod)
    from host.lj_accel import LJAccelerator
    return LJAccelerator, ip


def test_driver_matches_kernel_model_bit_exact(accel_cls):
    LJAccelerator, ip = accel_cls
    pos, L = fcc_lattice(5, 0.8)
    pos = pos + np.random.default_rng(3).normal(scale=0.08, size=pos.shape)

    acc = LJAccelerator("fake.bit", L=L, rc=2.5)
    F, pe = acc.forces(pos)
    expected = kernel_forces(pos, L, 2.5)

    assert ip.starts == 1
    assert np.array_equal(F, expected.F)      # same bits, same (original) atom order
    assert np.array_equal(pe, expected.pe)


def test_driver_set_box_and_repeat_calls(accel_cls):
    LJAccelerator, ip = accel_cls
    acc = LJAccelerator("fake.bit", L=10.0, rc=2.5)
    for m in (5, 6):                              # two different boxes, one accelerator
        pos, L = fcc_lattice(m, 0.8)
        acc.set_box(L, 2.5)
        F, pe = acc.forces(pos)
        expected = kernel_forces(pos, L, 2.5)
        assert np.array_equal(F, expected.F)
    assert ip.starts == 2
