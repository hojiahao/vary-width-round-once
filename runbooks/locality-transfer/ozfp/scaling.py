"""LDExp sensitivity control for the upstream GPU code on torch 2.6."""

from types import FunctionType, SimpleNamespace

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _ldexp(values, shifts, output, size, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < size
    x = tl.load(values + index, mask=mask, other=0.0)
    exponent = tl.load(shifts + index, mask=mask, other=0)
    tl.store(output + index, libdevice.ldexp(x, exponent), mask=mask)


def cuda_ldexp(values, shifts):
    """Use the CUDA binary64 ldexp operation for integer powers of two."""
    values = values.contiguous()
    shifts = shifts.int().expand_as(values).contiguous()
    output = torch.empty_like(values)
    size = values.numel()
    _ldexp[(triton.cdiv(size, 256),)](values, shifts, output, size, BLOCK=256)
    return output


def _with_globals(function, **replacements):
    """Give one function private symbols, leaving the imported modules untouched."""
    namespace = dict(function.__globals__, **replacements)
    return FunctionType(function.__code__, namespace, function.__name__,
                        function.__defaults__, function.__closure__)


def corrected_engine(engine):
    # Reuse all upstream code, substituting ldexp in its two host-side callers.
    local_torch = SimpleNamespace(**dict(vars(torch), ldexp=cuda_ldexp))
    scale = _with_globals(engine.II.scale_to_int, torch=local_torch)
    reduce = _with_globals(engine.CL.reduce_direct, torch=local_torch)
    product = _with_globals(engine.dgemm_ii_int8_direct,
                            II=SimpleNamespace(scale_to_int=scale),
                            CL=SimpleNamespace(reduce_direct=reduce))
    return product, scale
