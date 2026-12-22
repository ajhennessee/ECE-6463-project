"""PYNQ driver for the LJ force IP. Tested against a simulated IP, not yet on a board.

    acc = LJAccelerator("hw/overlay/lj.bit", L=8.55, rc=2.5)
    F, pe = acc.forces(pos)

Per call, the CPU builds the cell list, quantizes positions, writes the DDR buffers
and registers, starts the IP, and un-sorts the result. HP0 is not cache-coherent, so
inputs are flushed before the start and outputs invalidated after ap_done.
"""

import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from golden.cells import MAX_NC, build_cell_list  # noqa: E402
from golden.kernel_model import kernel_params, make_posq  # noqa: E402

MAX_N = 4096  # as in hls/lj_kernel.h
MAX_CELLS = MAX_NC**3

# Control register, offset 0x00.
AP_START = 1 << 0
AP_DONE = 1 << 1


def float_bits(x):
    """The bits of a float32 as an unsigned int."""
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class LJAccelerator:
    """LJ forces for one timestep, with a fixed box, cutoff and LJ parameters."""

    def __init__(self, bitfile, L, rc, eps=1.0, sigma=1.0, ip_name="lj_forces_0"):
        # Imported here so that the tests run without PYNQ.
        from pynq import Overlay, allocate

        self.set_box(L, rc, eps, sigma)

        self.overlay = Overlay(bitfile)
        self.ip = getattr(self.overlay, ip_name)

        # Contiguous DDR buffers, allocated once at full size.
        self.posq_buf = allocate(shape=(MAX_N, 4), dtype=np.uint32)
        # The IP reads whole 128-bit words: 513 entries round up to 516.
        self.cs_buf = allocate(shape=((MAX_CELLS + 1 + 3) // 4 * 4,), dtype=np.int32)
        self.force_buf = allocate(shape=(MAX_N, 4), dtype=np.float32)

        self.last_ip_seconds = None  # ap_start to ap_done, last call

    def set_box(self, L, rc, eps=1.0, sigma=1.0):
        """Change the box, cutoff or LJ parameters."""
        self.L, self.rc, self.eps, self.sigma = float(L), float(rc), float(eps), float(sigma)
        self.params = kernel_params(self.L, self.rc, self.eps, self.sigma)

    def _offset(self, name):
        """Byte offset of a register, read from the overlay's .hwh file."""
        return getattr(self.ip.register_map, name).address

    def _write_reg(self, name, value):
        self.ip.write(self._offset(name), int(value) & 0xFFFFFFFF)

    def _write_addr(self, name, addr):
        """64-bit buffer address, in two registers."""
        self._write_reg(name + "_1", addr & 0xFFFFFFFF)
        self._write_reg(name + "_2", addr >> 32)

    def _write_registers(self, n, nc):
        p = self.params
        self._write_reg("n", n)
        self._write_reg("nc", nc)
        self._write_reg("scale", float_bits(p["scale"]))
        self._write_reg("rc2", float_bits(p["rc2"]))
        self._write_reg("thr", p["thr"])
        self._write_reg("sigma2", float_bits(p["sigma2"]))
        self._write_reg("eps", float_bits(p["eps"]))
        self._write_reg("ecut", float_bits(p["ecut"]))
        self._write_addr("posq", self.posq_buf.device_address)
        self._write_addr("cell_start", self.cs_buf.device_address)
        self._write_addr("force_r", self.force_buf.device_address)  # HLS renames "force"

    def run_sorted(self, posq, cell_start, nc, timeout_s=5.0):
        """Run the IP on a prepared posq and cell_start. Returns float32 (n, 4), sorted."""
        n = len(posq)
        if n > MAX_N or len(cell_start) > MAX_CELLS + 1:
            raise ValueError(f"problem too large for this IP (n={n}, cells={len(cell_start) - 1})")

        self.posq_buf[:n] = posq
        self.cs_buf[: len(cell_start)] = cell_start
        self.posq_buf.flush()
        self.cs_buf.flush()

        self._write_registers(n, nc)
        t0 = time.perf_counter()
        self.ip.write(0x00, AP_START)

        while not (self.ip.read(0x00) & AP_DONE):
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("lj_forces did not finish; is the bitstream loaded?")
        self.last_ip_seconds = time.perf_counter() - t0

        self.force_buf.invalidate()
        return np.array(self.force_buf[:n])

    def forces(self, pos):
        """Forces (N, 3) and per-atom PE (N,) in original atom order."""
        cl = build_cell_list(pos, self.L, self.rc)
        posq = make_posq(cl)
        out = self.run_sorted(posq, cl.cell_start, cl.nc)

        F = np.empty((len(out), 3))
        pe = np.empty(len(out))
        F[cl.order] = out[:, :3]
        pe[cl.order] = out[:, 3]
        return F, pe

    def close(self):
        for buf in (self.posq_buf, self.cs_buf, self.force_buf):
            buf.freebuffer()
