# Oz-FP4 INT8 comparison

The adapter runs the authors' `dgemm_ii_int8_direct` from the
[Oz-FP4 release](https://github.com/FP4-is-All-you-Need/Oz-FP4/tree/dacafe6a7d34c2af0da45e7c9f4d8b9aa616af0f/kernel/g20_int8_engine)
on the current CUDA device. Use the [dependency setup](../README.md#build-and-run) to fetch the three source files and the MIT license at that revision. Importing the engine checks all three source
digests. The g20 experiment uses 19 INT8 matrix products and direct CRT
reconstruction. It shares the exponent conversion and constants from g17
and the reducer from g21. Describe it as the **INT8 control** from the
[FP4 study](https://arxiv.org/abs/2608.06812).

From the parent directory, with NumPy, PyTorch CUDA and Triton installed,
run the following rectangular smoke test. The first call measures the
unmodified result. The second checks every entry using the scaling control.

```python
import numpy as np
import torch
from ozfp import OzFP4, padded_shape
from ozfp.scaling import cuda_ldexp

rng = np.random.default_rng(54)
a = rng.integers(-16, 17, (67, 95)).astype(np.float64)
bt = rng.integers(-16, 17, (71, 95)).astype(np.float64)
c = np.full((67, 71), np.nan, dtype=np.float64)
run = OzFP4()
control = OzFP4(exact_scaling=True)
assert padded_shape(67, 71, 95) == (128, 128, 128)
expected = a @ bt.T  # All integer products and partial sums fit exactly.
assert run(a, bt, c) is c and np.isfinite(c).all()
original = c.copy()
print("Upstream mismatches", np.count_nonzero(c.view('u8') != expected.view('u8')))
c.fill(np.nan)
assert control(a, bt, c) is c
assert np.array_equal(c.view('u8'), expected.view('u8'))
assert control.changed_entries(a) == control.changed_entries(bt) == 0
assert control.changed_entries(np.array([[1., 2.**-55]])) == 1
run(a, bt, c)
assert np.array_equal(c.view('u8'), original.view('u8'))

e = torch.arange(-112, 17, device='cuda', dtype=torch.int32)
mantissa = torch.full_like(e, 2.**52, dtype=torch.float64)
reference = np.ldexp(mantissa.cpu().numpy(), e.cpu().numpy())
assert np.array_equal(cuda_ldexp(mantissa, e).cpu().numpy(), reference)
print("Torch scaling mismatches", e.cpu().numpy()[torch.ldexp(mantissa, e).cpu().numpy() != reference])
```

On the tested A100 with PyTorch 2.6.0, scaling an FP64 mantissa of
`2**52` by `2**-52` with `torch.ldexp` gave the predecessor of 1.
[PyTorch 2.6.0](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/BinaryOps.cpp#L1555-L1566)
computes a power of two and multiplies. The separate
`OzFP4(exact_scaling=True)` control substitutes CUDA libdevice
`__nv_ldexp` in the input conversion and final rescaling, using private
function bindings. The published code and global torch functions stay
available to the original comparator in the same process. This correction
retains the 53-bit shared-exponent conversion and its associated input loss.
Report timings and agreement for the two variants separately.

Warm up each shape before timing. Time the complete `run(a, bt, c)` call.
It transfers both C-contiguous FP64 operands, handles unmasked tile boundaries
by zero padding on-device, runs the upstream implementation and copies
the cropped result synchronously into the host output. The adapter limits
the inner dimension to the upstream analysis range of 1 through 16,384.
It pads the two output dimensions to multiples of 64 and the inner dimension
to a multiple of 128. Record both the original and padded dimensions.

The published g20 self-test computes a reference for the converted integers.
Run `changed_entries` separately on each input outside the timer to quantify
losses from shared-exponent conversion. For the paper compare every output
bit with a once-rounded reference computed from the original FP64 operands.
Report any mismatches, including signed zeros. Agreement on a given input
establishes empirical parity on that product.
