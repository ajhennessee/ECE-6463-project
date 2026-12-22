"""Read and write test-vector directories vectors/<case>/.

    params.txt       "key value" lines, in PARAM_KEYS order
    posq.bin         uint32 (N, 4)    kernel input
    cell_start.bin   int32 (nc**3+1)  kernel input
    order.bin        int32 (N)        original atom of each sorted slot
    model_force.bin  float32 (N, 4)   expected output, from golden/kernel_model.py
    ref_force.bin    float64 (N, 4)   float64 reference

Raw little-endian arrays in sorted order, no header. Floats in params.txt are
printed so that strtof recovers the exact float32.
"""

from pathlib import Path

import numpy as np

PARAM_KEYS = ["n", "nc", "L", "rc", "scale", "rc2", "thr", "sigma2", "eps", "ecut"]
INT_KEYS = {"n", "nc", "thr"}
FLOAT32_KEYS = {"scale", "rc2", "sigma2", "eps", "ecut"}  # register values

# filename -> (little-endian dtype, number of columns or None for 1-D)
BIN_FILES = {
    "posq.bin": ("<u4", 4),
    "cell_start.bin": ("<i4", None),
    "order.bin": ("<i4", None),
    "model_force.bin": ("<f4", 4),
    "ref_force.bin": ("<f8", 4),
}


def write_vectors(directory, params, posq, cell_start, order, model_force, ref_force):
    """Write one directory. Arrays must be in sorted order."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    lines = []
    for key in PARAM_KEYS:
        value = params[key]
        if key in INT_KEYS:
            lines.append(f"{key} {int(value)}")
        else:
            lines.append(f"{key} {float(value)!r}")
    (directory / "params.txt").write_text("\n".join(lines) + "\n")

    arrays = {
        "posq.bin": posq,
        "cell_start.bin": cell_start,
        "order.bin": order,
        "model_force.bin": model_force,
        "ref_force.bin": ref_force,
    }
    for name, arr in arrays.items():
        dtype, _ = BIN_FILES[name]
        np.ascontiguousarray(arr, dtype=dtype).tofile(directory / name)


def read_vectors(directory):
    """Read one directory into a dict: the parameters, and one array per .bin file."""
    directory = Path(directory)
    data = {}
    for line in (directory / "params.txt").read_text().splitlines():
        if not line.strip():
            continue
        key, value = line.split()
        if key in INT_KEYS:
            data[key] = int(value)
        elif key in FLOAT32_KEYS:
            data[key] = np.float32(float(value))
        else:
            data[key] = float(value)

    for name, (dtype, cols) in BIN_FILES.items():
        arr = np.fromfile(directory / name, dtype=dtype)
        if cols is not None:
            arr = arr.reshape(-1, cols)
        data[name.removesuffix(".bin")] = arr.astype(np.dtype(dtype).newbyteorder("="))
    return data
