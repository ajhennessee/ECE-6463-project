# IP interface

Source: [lj_kernel.h](../hls/lj_kernel.h) (types) and `lj_forces` in
[lj_kernel.cpp](../hls/lj_kernel.cpp) (ports).

## Operation

One call (one job) computes the Lennard-Jones force and potential energy of N identical atoms,
1 ≤ N ≤ 4096, in a cubic periodic box of side L with cutoff rc:

    F_i  = sum over j != i, r_ij < rc of (24 eps / r²) · (2 (σ/r)¹² − (σ/r)⁶) · d_ij
    PE_i = 1/2 · sum over j != i, r_ij < rc of [V(r_ij) − V(rc)]
    V(r) = 4 eps ((σ/r)¹² − (σ/r)⁶)

`d_ij` is r_i − r_j to the nearest periodic image. Every pair is computed twice, once for each atom,
so atom i's result is final when its own neighbors are done.

The box is divided into nc³ cells of side at least rc, 3 ≤ nc ≤ 8. All neighbors of an atom are then in
the 27 cells around it.

| | |
|---|---|
| **CPU** | integration, cell list, position quantization: O(N) |
| **IP** | about 500 candidate pairs per atom at density 0.8 |

## DDR buffers (AXI4 master, 128-bit)

| Buffer | Port | Length | One 128-bit beat, low bits first |
|---|---|---|---|
| `posq` (in) | `m_axi_gmem0` | N beats | `x`, `y`, `z` (uint32), `cell` (uint32) |
| `cell_start` (in) | `m_axi_gmem0` | ceil((nc³+1)/4) beats | four int32 entries |
| `force` (out) | `m_axi_gmem1` | N beats | `Fx`, `Fy`, `Fz`, `PE` (float32) |

- `x = floor(frac(X/L) · 2³²)`, a fraction of the box; same for y and z. The wrapping 32-bit difference
  of two positions is then the nearest-image separation in units of L/2³².
- `cell = cx | cy << 8 | cz << 16`.
- Atoms are sorted by cell index `cx + nc·(cy + nc·cz)`. Cell c holds slots `cell_start[c]` to
  `cell_start[c+1] − 1`, and `cell_start[nc³] = N`. `force` uses the same order.
- `cell_start` must be padded to a whole beat.

## Registers (AXI4-Lite, `s_axi_control`)

Offsets from the "S_AXILITE Registers" table of [csynth_nf16.rpt](../results/csynth_nf16.rpt).

| Offset | Name | Value |
|---|---|---|
| 0x00 | `CTRL` | bit 0 start, 1 done, 2 idle, 3 ready |
| 0x04, 0x08, 0x0c | `GIER`, `IP_IER`, `IP_ISR` | interrupts; the driver polls instead |
| 0x10, 0x14 | `posq_1`, `posq_2` | address, low and high word |
| 0x1c, 0x20 | `cell_start_1`, `cell_start_2` | address |
| 0x28, 0x2c | `force_r_1`, `force_r_2` | address; HLS renames `force` to `force_r` |
| 0x34 | `n` | N |
| 0x3c | `nc` | cells per side |
| 0x44 | `scale` | float32, L / 2³² |
| 0x4c | `rc2` | float32, rc² |
| 0x54 | `thr` | uint32, filter threshold ceil((rc/L · 2¹⁷ + √3)²) |
| 0x5c | `sigma2` | float32, σ² |
| 0x64 | `eps` | float32, ε |
| 0x6c | `ecut` | float32, V(rc) |

Call sequence ([lj_accel.py](../host/lj_accel.py)): write the buffers, flush the CPU cache, write the
registers, set start, poll done, invalidate the cache, read `force`.

## Internal messages (`hls::stream` FIFOs)

| Type | From → to | Fields |
|---|---|---|
| `job_t` | cell_fetch → cand_gen | `i` home atom; `jb`, `je` candidate slots [jb, je); `extra`, `more` further bundles needed; `empty`; `end`, `last` |
| `bundle_t` | cand_gen → filter_bank | `xi, yi, zi` home position; `xj, yj, zj`[NF] candidates; `valid` lane mask; `end`, `last` |
| `pair_t` | filter_bank → merge → force_calc | `dx, dy, dz` int32 separation; `end`, `last` |
| `contrib_t` | force_calc → accumulate | `fx, fy, fz, pe` float32; `end`, `last` |
| `force_t` | accumulate → store | `fx, fy, fz, pe` float32, one per atom |

**End protocol.** After an atom's last message comes one with `end` set. On the final atom `last` is also
set, and each task stops when it sees it. In an end `job_t`, `jb` instead carries the next home atom.
`filter_bank` copies the end message to all NF lanes, and `merge` turns those NF copies back into one.
So the number of results is always N, whatever the number of pairs.

## Limits the caller must respect

- rc ≤ L/3, so that nc ≥ 3. The driver checks this.
- No two atoms almost on top of each other. At r = 0 the force is infinite, and below roughly 0.3σ the
  force can exceed the accumulator range of about 5·10¹¹. Neither is detected.
