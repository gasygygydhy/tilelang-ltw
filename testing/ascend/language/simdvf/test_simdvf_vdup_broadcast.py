"""A minimal scalar broadcast (T.simd.vdup) for FP8 versus int8.

T.fill lowers to a scalar broadcast (vdup) followed by a vector store (vsts).
This file drives the broadcast directly so the two 8-bit element types can be
compared in isolation. An 8-bit element fills one 2048-bit vector register with
256 lanes, so int8 and fp8 share the lane count and the store shape; only the
register type differs.

int8 broadcasts its own value type (``vdup<int8_t>``). fp8 broadcasts through
its CCE builtin scalar type (``vdup<fp8_e4_t>`` / ``vdup<fp8_e5_t>``), which is
the path that decides whether the CANN package supports an fp8 scalar broadcast.
"""

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
import tilelang.testing

N = 256  # one 2048-bit vector register of 8-bit elements


def broadcast_kernel(out_dtype, scalar, broadcast_dtype):
    @T.prim_func
    def kernel(O: T.Buffer((N,), out_dtype)):
        with T.Kernel(1):
            temp = T.alloc_shared((N,), out_dtype)
            with T.SimdVF():
                T.simd.vsts(temp[0], T.simd.vdup(scalar, broadcast_dtype))
            T.copy(temp, O)

    return kernel


def int8_broadcast_kernel(value):
    return broadcast_kernel("int8", T.int8(value), "int8")


def fp8_broadcast_kernel(dtype, value):
    """Native fp8 broadcast.

    The scalar is cast to the fp8 element type before the broadcast, which is
    the same scalar form T.fill feeds to vdup, so this reproduces the fill path
    rather than passing a bare float32 literal.
    """
    return broadcast_kernel(dtype, T.cast(T.float32(value), dtype), dtype)


def test_int8_broadcast_uses_an_int8_register():
    """int8 broadcasts its own value type: a plain ``vdup<int8_t>``."""
    source = tilelang.lower(int8_broadcast_kernel(7), target="ascend").kernel_source
    assert "simd_inst::vdup<int8_t>(" in source
    assert "(__ubuf__ int8_t*)" in source
    assert "simd_inst::vdup<uint8_t>(" not in source


@pytest.mark.parametrize("dtype, fp8_type", [("float8_e4m3fn", "fp8_e4_t"), ("float8_e5m2", "fp8_e5_t")])
def test_fp8_broadcast_names_an_fp8_scalar(dtype, fp8_type):
    """An fp8 broadcast lowers onto the fp8 scalar register ``vdup<fp8_*>``."""
    source = tilelang.lower(fp8_broadcast_kernel(dtype, 1.0), target="ascend").kernel_source
    assert f"simd_inst::vdup<{fp8_type}>(" in source
    assert "simd_inst::vdup<uint8_t>(" not in source


def test_int8_broadcast_npu():
    value = -5
    compiled = tilelang.compile(int8_broadcast_kernel(value), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    assert torch.equal(out.cpu(), torch.full((N,), value, dtype=torch.int8))


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_broadcast_npu(dtype):
    compiled = tilelang.compile(fp8_broadcast_kernel(dtype, 1.0), target="ascend", out_idx=-1)
    out = compiled()
    torch.npu.synchronize()
    expected = torch.full((N,), 1.0, dtype=torch.float32).to(getattr(torch, dtype))
    assert torch.equal(out.cpu().view(torch.uint8), expected.view(torch.uint8))


if __name__ == "__main__":
    tilelang.testing.main()
