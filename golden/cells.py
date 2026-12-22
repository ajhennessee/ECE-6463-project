"""Cell list construction, done by the CPU.

The box is split into nc**3 cells of side >= rc. Atoms are stable-sorted by cell:
order[s] is the original atom in sorted slot s, and cell c holds the slots
cell_start[c] .. cell_start[c+1]-1.
"""

from collections import namedtuple

import numpy as np

MAX_NC = 8


def choose_nc(L, rc, max_nc=MAX_NC):
    """Cells per side, min(floor(L / rc), max_nc).

    Fewer than 3 is rejected: the 27 neighbor cells would not be distinct."""
    nc = min(int(np.floor(L / rc)), max_nc)
    if nc < 3:
        raise ValueError(
            f"nc = {nc} < 3 for L = {L}, rc = {rc}: the box is too small for the "
            "27-cell neighbor scheme (need L >= 3 * rc)."
        )
    return nc


def wrap_positions(pos, L):
    """Map positions into [0, L). Rounding can return exactly L, so callers clamp."""
    pos = np.asarray(pos, dtype=np.float64)
    return pos - L * np.floor(pos / L)


def neighbor_offsets():
    """The 27 neighbor-cell offsets, shape (27, 3), x varying fastest."""
    k = np.arange(27)
    return np.stack([k % 3 - 1, (k // 3) % 3 - 1, k // 9 - 1], axis=1)


def cellcode_from_xyz(cell_xyz):
    """Pack cell coordinates as cx | cy << 8 | cz << 16 (uint32)."""
    cell_xyz = np.asarray(cell_xyz, dtype=np.uint32)
    return cell_xyz[:, 0] | (cell_xyz[:, 1] << 8) | (cell_xyz[:, 2] << 16)


def xyz_from_cellcode(cellcode):
    """Inverse of cellcode_from_xyz, int64 (N, 3)."""
    cellcode = np.asarray(cellcode, dtype=np.uint32)
    return np.stack(
        [cellcode & 0xFF, (cellcode >> 8) & 0xFF, (cellcode >> 16) & 0xFF], axis=1
    ).astype(np.int64)


CellList = namedtuple(
    "CellList",
    [
        "nc",  # cells per side
        "L",  # box side
        "order",  # int64 (N,): order[s] = original atom id in sorted slot s
        "cell_start",  # int32 (nc**3 + 1,): first sorted slot of each cell
        "cell_xyz",  # int64 (N, 3): (cx, cy, cz) of each atom, SORTED order
        "cell_index",  # int64 (N,): linear cell index c of each atom, SORTED order
        "cellcode",  # uint32 (N,): packed cell code, SORTED order
        "pos_sorted",  # float64 (N, 3): wrapped positions, SORTED order
    ],
)


def counting_sort_reference(cell_index, n_cells):
    """Textbook counting sort, used by the tests to check build_cell_list."""
    n = len(cell_index)
    count = [0] * n_cells
    for c in cell_index:
        count[c] += 1
    cell_start = [0] * (n_cells + 1)
    for c in range(n_cells):
        cell_start[c + 1] = cell_start[c] + count[c]
    next_slot = list(cell_start[:n_cells])
    order = [0] * n
    for atom_id, c in enumerate(cell_index):
        order[next_slot[c]] = atom_id
        next_slot[c] += 1
    return np.array(order, dtype=np.int64), np.array(cell_start, dtype=np.int32)


def build_cell_list(pos, L, rc, max_nc=MAX_NC):
    """Build the CellList of positions (N, 3) in a periodic box of side L."""
    pos = np.asarray(pos, dtype=np.float64)
    nc = choose_nc(L, rc, max_nc)
    n_cells = nc**3

    wrapped = wrap_positions(pos, L)
    # The clamp handles x_wrapped == L.
    cell_xyz = np.minimum(np.floor(wrapped / L * nc).astype(np.int64), nc - 1)
    cell_index = cell_xyz[:, 0] + nc * (cell_xyz[:, 1] + nc * cell_xyz[:, 2])

    order = np.argsort(cell_index, kind="stable")

    counts = np.bincount(cell_index, minlength=n_cells)
    cell_start = np.zeros(n_cells + 1, dtype=np.int32)
    cell_start[1:] = np.cumsum(counts)

    cell_xyz_sorted = cell_xyz[order]
    return CellList(
        nc=nc,
        L=float(L),
        order=order,
        cell_start=cell_start,
        cell_xyz=cell_xyz_sorted,
        cell_index=cell_index[order],
        cellcode=cellcode_from_xyz(cell_xyz_sorted),
        pos_sorted=wrapped[order],
    )
