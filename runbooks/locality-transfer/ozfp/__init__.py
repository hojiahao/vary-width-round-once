"""Host-to-host adapter for the Oz-FP4 authors' 19-modulus INT8 experiment."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


REVISION = "dacafe6a7d34c2af0da45e7c9f4d8b9aa616af0f"
_UPSTREAM = Path(__file__).resolve().parent / "upstream" / "kernel"
_DIGESTS = {
    "g17_fp4mod2_dgemm/dgemm_ii.py": "c2ac8dfc893b86edac68a9175538f2e244891533ca4b3dfe5c70db258319d66a",
    "g20_int8_engine/dgemm_int8.py": "2346d3ec1d0bdea097d240cf913d43c4b6f02e439bfc9547dcd6bb25086b72d0",
    "g21_crt_light/crt_light.py": "74c9230a664c2d88a1928f00caf3914f8595a29e2a52c175c6257a069a1300f0",
}


def _load_engine():
    for relative, digest in _DIGESTS.items():
        source = _UPSTREAM / relative
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Oz-FP4 source mismatch at {source}")
        loaded = sys.modules.get(source.stem)
        if loaded is not None and Path(loaded.__file__).resolve() != source:
            raise RuntimeError(f"Conflicting module {loaded.__file__}")
    # The released driver adds its two sibling directories to the import path.
    original_path = sys.path.copy()
    try:
        sys.path.insert(0, str(_UPSTREAM / "g20_int8_engine"))
        import dgemm_int8
        return dgemm_int8
    finally:
        sys.path[:] = original_path


def padded_shape(m, n, k):
    """Round up to the unmasked encoder tiles and the direct CRT tile."""
    if min(m, n, k) < 1 or k > 16384:
        raise ValueError("Oz-FP4 requires positive dimensions with k <= 16384")
    return (m + 63) // 64 * 64, (n + 63) // 64 * 64, (k + 127) // 128 * 128


class OzFP4:
    """Run the published g20 INT8 engine on the current CUDA device."""

    def __init__(self, *, exact_scaling=False):
        import torch

        self.torch = torch
        self.engine = _load_engine()
        if exact_scaling:
            from .scaling import corrected_engine

            self.product, self.scale = corrected_engine(self.engine)
        else:
            self.product = self.engine.dgemm_ii_int8_direct
            self.scale = self.engine.II.scale_to_int

    def _to_device(self, host, rows, cols):
        device = self.torch.from_numpy(host).cuda()
        if device.shape == (rows, cols):
            return device
        return self.torch.nn.functional.pad(
            device, (0, cols - host.shape[1], 0, rows - host.shape[0])
        )

    def __call__(self, a, bt, c):
        """Copy A and B-transpose to CUDA and return A @ B in the supplied C."""
        for matrix in (a, bt, c):
            if matrix.ndim != 2 or matrix.dtype != np.float64 or not matrix.flags.c_contiguous:
                raise ValueError("Expected C-contiguous binary64 matrices")
        m, k = a.shape
        n = bt.shape[0]
        if bt.shape[1] != k or c.shape != (m, n) or not c.flags.writeable:
            raise ValueError("Expected compatible A, B-transpose and writable C")
        padded_m, padded_n, padded_k = padded_shape(m, n, k)
        left = self._to_device(a, padded_m, padded_k)
        right_t = self._to_device(bt, padded_n, padded_k)
        result = self.product(left, right_t.t())
        self.torch.from_numpy(c).copy_(result[:m, :n].contiguous(), non_blocking=False)
        return c

    def changed_entries(self, rows):
        """Count entries altered by the upstream shared-exponent conversion.

        Apply to A and B-transpose separately, outside timed runs.
        """
        from .scaling import cuda_ldexp

        tensor = self.torch.from_numpy(rows).cuda()
        ints, exponents = self.scale(tensor, axis=1)
        restored = cuda_ldexp(ints.double(), exponents[:, None] - 52)
        return int((restored != tensor).sum().item())
