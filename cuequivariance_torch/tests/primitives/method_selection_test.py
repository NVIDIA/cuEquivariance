# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import io
import sys
import types

import pytest
import torch
from cuequivariance_torch.primitives import (
    segmented_polynomial,
    segmented_polynomial_uniform_1d,
)

import cuequivariance as cue
import cuequivariance_torch as cuet


@pytest.fixture
def no_backend(monkeypatch):
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", False)


def test_unstated_method_falls_back(no_backend):
    with pytest.warns(UserWarning, match="Falling back to naive"):
        m = cuet.SphericalHarmonics([0, 1, 2])
    assert m.f.method == "naive"
    assert m(torch.randn(4, 3)).shape == (4, 9)


def test_only_a_caller_that_gives_no_method_and_no_preference_is_warned(no_backend):
    poly = cue.descriptors.spherical_harmonics(cue.SO3(1), [0, 1, 2]).polynomial
    with pytest.warns(UserWarning, match="Hello!"):
        assert cuet.SegmentedPolynomial(poly).method == "naive"
    with pytest.warns(UserWarning, match="Falling back to naive") as warned:
        cuet.SphericalHarmonics([0, 1, 2])
    assert not any("Hello!" in str(w.message) for w in warned)


@pytest.mark.parametrize("method", ["uniform_1d", "fused_tp", "indexed_linear"])
def test_stated_cuda_method_raises(no_backend, method):
    poly = cue.descriptors.spherical_harmonics(cue.SO3(1), [0, 1, 2]).polynomial
    with pytest.raises(ImportError, match="requires cuequivariance_ops_torch"):
        cuet.SegmentedPolynomial(poly, method=method)


@pytest.mark.parametrize("argument", ["method", "preferred_method"])
def test_misspelled_method_raises_without_the_backend(no_backend, argument):
    poly = cue.descriptors.spherical_harmonics(cue.SO3(1), [0, 1, 2]).polynomial
    with pytest.raises(ValueError, match="bogus"):
        cuet.SegmentedPolynomial(poly, **{argument: "bogus"})


def test_stated_cuda_method_raises_in_layer(no_backend):
    with pytest.raises(ImportError, match="requires cuequivariance_ops_torch"):
        cuet.SphericalHarmonics([0, 1, 2], method="uniform_1d")


def test_unstated_method_raises_when_the_selected_implementation_fails(monkeypatch):
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    monkeypatch.setattr(segmented_polynomial_uniform_1d, "uniform_1d", None)
    with pytest.raises(ImportError, match="uniform_1d"):
        cuet.SphericalHarmonics([0, 1, 2])


def test_naive_method_needs_no_backend(no_backend):
    m = cuet.SphericalHarmonics([0, 1, 2], method="naive")
    assert m.f.method == "naive"


def _spherical_harmonics(**kwargs):
    return cuet.SphericalHarmonics([0, 1, 2], **kwargs)


def _fully_connected(**kwargs):
    irreps = cue.Irreps("SO3", "2x0 + 2x1")
    return cuet.FullyConnectedTensorProduct(irreps, irreps, irreps, **kwargs)


def test_default_fully_connected_preserves_double_precision_without_backend(no_backend):
    scalar = cue.Irreps("SO3", "1x0")
    with pytest.warns(UserWarning, match="Falling back to naive"):
        layer = cuet.FullyConnectedTensorProduct(
            scalar, scalar, scalar, layout=cue.ir_mul, dtype=torch.float32
        ).double()
    with torch.no_grad():
        layer.weight.fill_(1)
    x = torch.tensor([[1.0 + 2**-30]], dtype=torch.float64)
    torch.testing.assert_close(layer(x, torch.ones_like(x)), x, rtol=0, atol=0)


@pytest.fixture
def fused_tp_math_dtypes(monkeypatch):
    """Stand in for the fused_tp implementation and collect the math dtypes it is given."""
    received = []

    def fused_tp(polynomial, math_dtype, *args):
        received.append(math_dtype)
        return torch.nn.Identity()

    monkeypatch.setattr(segmented_polynomial, "SegmentedPolynomialFusedTP", fused_tp)
    return received


def test_fully_connected_gives_fused_tp_its_dtype_through_a_save_and_load(
    monkeypatch, fused_tp_math_dtypes
):
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    file = io.BytesIO()
    torch.save(_fully_connected(dtype=torch.float64), file)
    loaded = torch.load(io.BytesIO(file.getvalue()), weights_only=False)
    assert loaded.f.method == "fused_tp"
    assert fused_tp_math_dtypes == [torch.float64, torch.float64]


@pytest.fixture
def fused_tp_without_cpu_support(monkeypatch):
    """Stand in for the fused_tp implementation, which cannot run inputs on the CPU."""

    class FusedTP(torch.nn.Module):
        def forward(self, *args):
            raise AssertionError("fused_tp was called with inputs on the CPU")

    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    monkeypatch.setattr(
        segmented_polynomial, "SegmentedPolynomialFusedTP", lambda *args: FusedTP()
    )


def _maybe_compiled(module, compiled, **kwargs):
    if not compiled:
        return module
    # an earlier test may have made torch.compile give up on these forward methods
    torch._dynamo.reset()
    return torch.compile(module, **kwargs)


@pytest.mark.parametrize("compiled", [False, True])
def test_stated_fused_tp_raises_for_cpu_inputs(fused_tp_without_cpu_support, compiled):
    # backend="eager": the error is raised while torch.compile traces the forward
    layer = _maybe_compiled(
        _fully_connected(method="fused_tp"), compiled, backend="eager"
    )
    x = torch.randn(4, 8)
    with pytest.raises(NotImplementedError, match="does not support inputs on the CPU"):
        layer(x, x)


def _assert_runs_as_naive_on_the_cpu(layer, call, **kwargs):
    x = torch.randn(4, 8)
    with pytest.warns(UserWarning, match="Fused TP is not supported on CPU"):
        out = call(x, x)
    naive = _fully_connected(method="naive", **kwargs)
    with torch.no_grad():
        naive.weight.copy_(layer.weight)
    torch.testing.assert_close(out, naive(x, x))


def test_unstated_fused_tp_falls_back_for_cpu_inputs(fused_tp_without_cpu_support):
    layer = _fully_connected()
    assert layer.f.method == "fused_tp"
    _assert_runs_as_naive_on_the_cpu(layer, layer)


def test_unstated_fused_tp_falls_back_for_cpu_inputs_under_compile():
    # needs the real fused_tp: torch.compile runs a forward that raises in eager mode instead
    pytest.importorskip("cuequivariance_ops_torch")
    layer = _fully_connected(layout=cue.ir_mul)
    assert layer.f.method == "fused_tp"
    _assert_runs_as_naive_on_the_cpu(
        layer, _maybe_compiled(layer, True), layout=cue.ir_mul
    )


@pytest.mark.parametrize(
    "build, shapes",
    [(_spherical_harmonics, [(4, 3)]), (_fully_connected, [(4, 8), (4, 8)])],
)
def test_layer_saved_with_naive_stays_naive_when_loaded(monkeypatch, build, shapes):
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", False)
    layer = build()
    inputs = [torch.randn(shape) for shape in shapes]
    expected = layer(*inputs)
    file = io.BytesIO()
    torch.save(layer, file)
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    loaded = torch.load(io.BytesIO(file.getvalue()), weights_only=False)
    assert loaded.f.method == "naive"
    torch.testing.assert_close(loaded(*inputs), expected)


@pytest.mark.parametrize(
    "build, method, implementation",
    [
        (_spherical_harmonics, "uniform_1d", "SegmentedPolynomialFromUniform1dJit"),
        (_fully_connected, "fused_tp", "SegmentedPolynomialFusedTP"),
    ],
)
def test_loaded_layer_without_the_backend_falls_back_or_raises(
    monkeypatch, build, method, implementation
):
    def save(layer):
        file = io.BytesIO()
        torch.save(layer, file)
        return file.getvalue()

    def load(saved):
        return torch.load(io.BytesIO(saved), weights_only=False)

    # the layers are saved where the backend imports and loaded where it does not
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    monkeypatch.setattr(
        segmented_polynomial, implementation, lambda *args: torch.nn.Identity()
    )
    unstated, stated = build(), build(method=method)
    assert unstated.f.method == stated.f.method == method
    unstated, stated = save(unstated), save(stated)
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", False)

    with pytest.warns(UserWarning, match="Falling back to naive"):
        assert load(unstated).f.method == "naive"
    with pytest.raises(ImportError, match="requires cuequivariance_ops_torch"):
        load(stated)


_SO3 = cue.Irreps("SO3", "2x0 + 2x1")
_O3 = cue.Irreps("O3", "2x0e + 2x1o")


@pytest.mark.parametrize(
    "build",
    [
        lambda **kw: cuet.ChannelWiseTensorProduct(_SO3, _SO3, layout=cue.ir_mul, **kw),
        _fully_connected,
        lambda **kw: cuet.Linear(_SO3, _SO3, layout=cue.ir_mul, **kw),
        lambda **kw: cuet.SymmetricContraction(
            _SO3, _SO3, 2, 3, layout=cue.ir_mul, **kw
        ),
        _spherical_harmonics,
        lambda **kw: cuet.Rotation(_SO3, layout=cue.ir_mul, **kw),
        lambda **kw: cuet.Inversion(_O3, layout=cue.ir_mul, **kw),
    ],
    ids=[
        "ChannelWiseTensorProduct",
        "FullyConnectedTensorProduct",
        "Linear",
        "SymmetricContraction",
        "SphericalHarmonics",
        "Rotation",
        "Inversion",
    ],
)
def test_layer_method_is_the_method_in_use(build):
    layer = build(method="naive")
    assert layer.method == layer.f.method == "naive"
    with pytest.raises(AttributeError):
        layer.method = "uniform_1d"


def test_layer_method_ignores_the_value_an_earlier_version_saved():
    # earlier versions kept the method in an attribute of the layer, and torch.save stored it
    layer = _spherical_harmonics(method="naive")
    layer.__dict__["method"] = "uniform_1d"
    file = io.BytesIO()
    torch.save(layer, file)
    loaded = torch.load(io.BytesIO(file.getvalue()), weights_only=False)
    assert loaded.__dict__["method"] == "uniform_1d"
    assert loaded.method == "naive"


def test_transpose_method(no_backend):
    segments = [(2, 3), (4, 5)]
    with pytest.raises(ImportError, match="requires cuequivariance_ops_torch"):
        cuet.TransposeSegments(segments, method="segmented_transpose")
    with pytest.raises(ValueError, match="Invalid method"):
        cuet.TransposeSegments(segments, method="uniform_1d")

    x = torch.randn(3, 26)
    torch.testing.assert_close(
        cuet.TransposeSegments(segments)(x),
        cuet.TransposeSegments(segments, method="naive")(x),
    )


@pytest.mark.parametrize("target", [cue.mul_ir, cue.ir_mul])
def test_transpose_irreps_layout_rejects_a_misspelled_method(target):
    irreps = cue.Irreps("SO3", "2x1")
    with pytest.raises(ValueError, match="Invalid method"):
        cuet.TransposeIrrepsLayout(
            irreps, source=cue.mul_ir, target=target, method="segmented_tranpose"
        )


@pytest.fixture
def backend_and_gpu_reported(monkeypatch):
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_unstated_transpose_follows_the_input_device(backend_and_gpu_reported):
    segments = [(2, 3), (4, 5)]
    x = torch.randn(3, 26)
    torch.testing.assert_close(
        cuet.TransposeSegments(segments)(x),
        cuet.TransposeSegments(segments, method="naive")(x),
    )


def test_fx_traced_unstated_transpose_follows_the_input_device(
    backend_and_gpu_reported,
):
    segments = [(2, 3), (4, 5)]
    x = torch.randn(3, 26)
    traced = torch.fx.symbolic_trace(cuet.TransposeSegments(segments))
    torch.testing.assert_close(
        traced(x), cuet.TransposeSegments(segments, method="naive")(x)
    )


def test_unstated_transpose_on_each_device():
    segments = [(2, 3), (2, 2)]
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10, 11, 12, 13]])
    xt = torch.tensor([[1.0, 4.0, 2.0, 5.0, 3.0, 6.0, 10, 12, 11, 13]])
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]

    m = cuet.TransposeSegments(segments, devices[-1])
    for f in (m, torch.fx.symbolic_trace(m)):
        for device in devices:
            torch.testing.assert_close(f(x.to(device)), xt.to(device))


def test_unstated_transpose_built_with_the_backend_runs_without_it(monkeypatch):
    segments = [(2, 3), (4, 5)]
    x = torch.randn(3, 26)
    expected = cuet.TransposeSegments(segments, method="naive")(x)
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    m = cuet.TransposeSegments(segments)
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", False)
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", None)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        torch.testing.assert_close(m.to(device)(x.to(device)).cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA input")
def test_transpose_saved_without_the_backend_stays_on_pytorch_when_loaded(monkeypatch):
    segments = [(2, 3), (4, 5)]
    x = torch.randn(3, 26, device="cuda")
    expected = cuet.TransposeSegments(segments, method="naive").cuda()(x)
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", False)
    file = io.BytesIO()
    torch.save(cuet.TransposeSegments(segments), file)
    monkeypatch.setattr(segmented_polynomial, "HAS_CUE_OPS", True)
    # the kernel cannot be imported here, so reaching for it would raise
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", None)
    loaded = torch.load(io.BytesIO(file.getvalue()), weights_only=False).cuda()
    torch.testing.assert_close(loaded(x), expected)


def test_unstated_transpose_keeps_the_segments_it_was_built_with(
    backend_and_gpu_reported,
):
    segments = [(2, 3)]
    m = cuet.TransposeSegments(segments)
    segments[0] = (3, 2)
    x = torch.randn(4, 6)
    torch.testing.assert_close(
        m(x), cuet.TransposeSegments([(2, 3)], method="naive")(x)
    )


def test_transpose_with_a_backend_that_lacks_the_kernel(
    backend_and_gpu_reported, monkeypatch
):
    backend = types.ModuleType("cuequivariance_ops_torch")
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", backend)
    # "from package import name" also finds a loaded submodule called name
    monkeypatch.delitem(
        sys.modules, "cuequivariance_ops_torch.segmented_transpose", raising=False
    )
    segments = [(2, 3), (4, 5)]
    x = torch.randn(3, 26)

    torch.testing.assert_close(
        cuet.TransposeSegments(segments)(x),
        cuet.TransposeSegments(segments, method="naive")(x),
    )
    with pytest.raises(ImportError, match="segmented_transpose"):
        cuet.TransposeSegments(segments, method="segmented_transpose")(x)
