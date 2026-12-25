"""Uncentered lag Gram products for an ECG trajectory matrix.

Moody and Mark, MIT-BIH Arrhythmia Database v1.0.0, record 208, MLII,
19:35–24:35 (360 Hz). Data DOI https://doi.org/10.13026/C2F305
SciPy distributes this 108,000-sample excerpt as ecg.dat at
https://raw.githubusercontent.com/scipy/dataset-ecg/e35b2263c86aff8f8a3aa7c3eb3d90f2b07c70d2/ecg.dat
The digest and mV conversion follow scipy.datasets.electrocardiogram.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np


ECG_SHA256 = "f20ad3365fb9b7f845d0e5c48b6fe67081377ee466c3a220b7f69f35c8958baf"


def read_trace(input_path: Path, *, counts=False):
    path = input_path / "ecg.dat"
    if sha256(path.read_bytes()).hexdigest() != ECG_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    with np.load(path, allow_pickle=False) as data:
        values = data["ecg"].astype(np.float64) - 1024
        if not counts:
            values /= 200.0

    return values


WINDOWS = {720: 180, 1440: 90}


def trajectory(values, length):
    # The last column ends at the final measured sample for either window.
    windows = np.lib.stride_tricks.sliding_window_view(values, length)[::WINDOWS[length]]
    return np.ascontiguousarray(windows.T)


def cases(input_path: Path, *, counts=False):
    """Yield H and H-transpose for 2 s and 4 s windows of the whole trace."""
    values = read_trace(input_path, counts=counts)
    for length in WINDOWS:
        unit = "counts" if counts else "mv"
        h = trajectory(values, length)
        yield f"ecg_{unit}_{length}", h, h.T
