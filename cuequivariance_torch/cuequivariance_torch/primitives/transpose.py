# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from typing import Optional

import torch
import torch.fx
from cuequivariance_torch.primitives import segmented_polynomial

import cuequivariance as cue

METHODS = ("naive", "segmented_transpose")


class TransposeIrrepsLayout(torch.nn.Module):
    """Transpose the irreps layout of a tensor.

    Args:
        irreps (Irreps): The irreps of the tensor.
        source (IrrepsLayout): The source layout.
        target (IrrepsLayout): The target layout.
        device (torch.device, optional): The device to use for the operation.
        method (str, optional): The implementation to use. By default it is chosen at each call:
            the CUDA kernel if ``cuequivariance_ops_torch`` is available and the input is on a GPU,
            otherwise a PyTorch implementation. A layer built without ``cuequivariance_ops_torch``
            always uses the PyTorch implementation, also after it is saved and loaded.
            ``"naive"`` always uses the PyTorch implementation. ``"segmented_transpose"`` always uses
            the CUDA kernel and raises ``ImportError`` if ``cuequivariance_ops_torch`` is not available.
    """

    def __init__(
        self,
        irreps: cue.Irreps,
        *,
        source: cue.IrrepsLayout,
        target: cue.IrrepsLayout,
        device: Optional[torch.device] = None,
        method: Optional[str] = None,
    ):
        super().__init__()

        if method not in (None, *METHODS):
            raise ValueError(f"Invalid method: {method}")

        if (source, target) == (cue.mul_ir, cue.ir_mul):
            self.f = TransposeSegments(
                [(mul, ir.dim) for mul, ir in irreps],
                device=device,
                method=method,
            )
        elif (source, target) == (cue.ir_mul, cue.mul_ir):
            self.f = TransposeSegments(
                [(ir.dim, mul) for mul, ir in irreps],
                device=device,
                method=method,
            )
        else:
            self.f = torch.nn.Identity()

        self.source, self.target = source, target

    # def extra_repr(self) -> str:
    #     return f"{self.source} -> {self.target}"

    def __repr__(self):
        return f"TransposeIrrepsLayout({self.source} -> {self.target})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Perform the transposition.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The transposed tensor.
        """

        return self.f(x)


class TransposeSegments(torch.nn.Module):
    def __init__(
        self,
        segments: list[tuple[int, int]],
        device: Optional[torch.device] = None,
        method: Optional[str] = None,
    ):
        super().__init__()

        if method not in (None, *METHODS):
            raise ValueError(f"Invalid method: {method}")

        info = _transpose_info(segments, device=device)
        self.f = None

        if info is not None:
            if method == "segmented_transpose":
                segmented_polynomial.require_backend(method)
                self.f = _transpose(info).to(device=device)
            elif method is None and segmented_polynomial.HAS_CUE_OPS:
                self.f = _transpose_any_device(info, segments).to(device=device)

            if self.f is None:
                self.f = _transpose_segments_fx(segments).to(device=device)
        else:
            self.f = torch.nn.Identity()

    def __repr__(self):
        return "TransposeSegments()"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform the transposition of the input tensor using either a CUDA kernel or a PyTorch implementation.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor to be transposed.

        Returns
        -------
        torch.Tensor
            The transposed tensor.
        """
        return self.f(x)


def _transpose_segments_fx(segments: list[tuple[int, int]]) -> torch.nn.Module:
    graph = torch.fx.Graph()
    tracer = torch.fx.proxy.GraphAppendingTracer(graph)
    x = torch.fx.Proxy(graph.placeholder("input"), tracer)
    outputs = []

    source = cue.SegmentedOperand(ndim=2, segments=segments)
    for sl, (u, v) in zip(source.segment_slices(), source.segments):
        outputs += [
            x[..., sl]
            .reshape(x.shape[:-1] + (u, v))
            .transpose(-2, -1)
            .reshape(x.shape[:-1] + (v * u,))
        ]
    output = torch.cat(outputs, dim=-1)
    graph.output(output.node)
    graph.lint()
    graphmod = torch.fx.GraphModule(torch.nn.Module(), graph)
    return graphmod


def _transpose_info(
    segments: list[tuple[int, int]], device
) -> Optional[torch.IntTensor]:
    info = []
    offset = 0
    is_trivial = True
    for u, v in segments:
        info.append([offset, u, v, -1])
        offset += u * v
        is_trivial = is_trivial and (u == 1 or v == 1)

    if is_trivial:
        return None
    return torch.IntTensor(info).to(device=device)


class _transpose(torch.nn.Module):
    def __init__(self, info: torch.IntTensor):
        super().__init__()
        self.register_buffer("_info", info, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from cuequivariance_ops_torch import segmented_transpose

        return segmented_transpose(x, self._info, True)


# torch.fx records a call to this function as one step, so the device is checked when the graph runs
@torch.fx.wrap
def _transpose_on_input_device(
    x: torch.Tensor, info: torch.Tensor, cpu_steps: torch.nn.Module
) -> torch.Tensor:
    if x.is_cuda and segmented_polynomial.HAS_CUE_OPS:
        from cuequivariance_ops_torch import segmented_transpose

        return segmented_transpose(x, info, True)
    return cpu_steps(x)


class _transpose_any_device(torch.nn.Module):
    def __init__(self, info: torch.IntTensor, segments: list[tuple[int, int]]):
        super().__init__()
        self.register_buffer("_info", info, persistent=False)
        self.cpu_steps = _transpose_segments_fx(segments)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _transpose_on_input_device(x, self._info, self.cpu_steps)
