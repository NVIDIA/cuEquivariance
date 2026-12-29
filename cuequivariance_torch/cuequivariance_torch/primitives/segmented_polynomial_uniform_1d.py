# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from itertools import accumulate
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

import cuequivariance as cue

try:
    from cuequivariance_ops_torch.uniform_1d import (
        BATCH_DIM_AUTO,
        BATCH_DIM_BATCHED,
        BATCH_DIM_INDEXED,
        BATCH_DIM_SHARED,
        export_arguments,
        exporting,
        register_descriptor,
    )

    def uniform_1d(
        handle: int,
        math_dtype: torch.dtype,
        num_index: int,
        batch_dim: List[int],
        index_buffer: List[int],
        batch_size: int,
        tensors: List[torch.Tensor],
        descriptor_text: Optional[torch.Tensor],
        output_layout: Optional[List[int]],
    ) -> List[torch.Tensor]:
        return torch.ops.cuequivariance.uniform_1d.v2(
            handle,
            math_dtype,
            num_index,
            batch_dim,
            index_buffer,
            batch_size,
            tensors,
            None,
            descriptor_text,
            output_layout,
        )

    _IMPORT_ERROR = None
except ImportError as error:
    uniform_1d = None
    _IMPORT_ERROR = error


class SegmentedPolynomialFromUniform1dJit(nn.Module):
    def __init__(
        self,
        polynomial: cue.SegmentedPolynomial,
        math_dtype: Optional[str | torch.dtype] = None,
        output_dtype_map: List[int] = None,
        name: str = "segmented_polynomial",
        options: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()

        self._polynomial_orig = polynomial
        self._output_dtype_map_orig = output_dtype_map
        self._options_orig = options

        if uniform_1d is None:
            raise ImportError(
                "Failed to construct SegmentedPolynomialFromUniform1dJit: method 'uniform_1d' "
                "needs the 'cuequivariance_ops_torch' release that matches this version of "
                "'cuequivariance_torch'. Please install it, or upgrade it if an older version "
                "is installed."
            ) from _IMPORT_ERROR

        try:
            polynomial = polynomial.flatten_coefficient_modes()
        except ValueError as e:
            raise ValueError(
                "Failed to prepare polynomial for method 'uniform_1d': this method "
                "does not support coefficient modes and automatic flattening with "
                "'flatten_coefficient_modes()' failed.\n"
                f"Original error:\n{e}\n"
                f"Problematic polynomial:\n{polynomial}"
            ) from e

        polynomial = polynomial.squeeze_modes()

        operand_extent = None
        for o in polynomial.operands:
            torch._assert(
                o.ndim in [0, 1],
                "For method 'uniform_1d', only 0D (scalar) or 1D operands are supported.",
            )
            torch._assert(
                all(len(s) == o.ndim for s in o.segments),
                "For method 'uniform_1d', all segments of an operand must have the same "
                "number of dimensions as the operand.",
            )
            torch._assert(
                o.all_same_segment_shape(),
                "For method 'uniform_1d', all segments of a given operand must have the "
                "same shape. If segment extents differ but share a non-trivial greatest "
                "common divisor, you may preprocess the polynomial with 'split_mode()' "
                "on the corresponding mode to factor out this divisor and obtain "
                "uniform segment extents. Using 'split_mode()' in this way increases "
                "the number of segments and tensor-product paths, which can degrade "
                "performance. In particular, choosing a very small common divisor "
                "relative to the largest extent (for example, extents [64, 128, 2] "
                "with gcd=2) creates many short segments, and segment extents smaller "
                "than 32 or not divisible by 32 are generally inefficient on the GPU.",
            )
            if o.ndim == 1 and len(o.segments) > 0:
                if operand_extent is None:
                    (operand_extent,) = o.segment_shape
                else:
                    torch._assert(
                        (operand_extent,) == o.segment_shape,
                        "For method 'uniform_1d', all 1D operands must share the same "
                        "segment extent (a single uniform mode across operands).",
                    )
        if operand_extent is None:
            operand_extent = 1

        for o, stp in polynomial.operations:
            torch._assert(
                stp.num_operands == len(o.buffers),
                "In method 'uniform_1d', the number of STP operands must match the "
                "number of buffers referenced by each operation.",
            )
            torch._assert(
                stp.coefficient_subscripts == "",
                "In method 'uniform_1d', coefficients must be scalar "
                "(coefficient_subscripts must be empty).",
            )

        self.num_inputs = polynomial.num_inputs
        self.num_outputs = polynomial.num_outputs
        self.name = name
        if isinstance(math_dtype, str):
            try:
                # Accept string names like "float32" or "float64"
                math_dtype = getattr(torch, math_dtype)
            except AttributeError:
                raise ValueError(
                    f"Invalid math_dtype '{math_dtype}' for method 'uniform_1d'. "
                    "Expected 'float32', 'float64', or None."
                )
        if math_dtype not in [None, torch.float32, torch.float64]:
            raise ValueError(
                "For method 'uniform_1d', math_dtype must be 'float32', "
                "'float64', or None; got "
                f"{math_dtype}"
            )
        self.math_dtype = math_dtype
        buffer_dim = [o.ndim for o in polynomial.operands]
        torch._assert(
            all(dim in [0, 1] for dim in buffer_dim),
            "For method 'uniform_1d', buffer dimensions must be 0 or 1.",
        )
        buffer_num_segments = [len(o.segments) for o in polynomial.operands]
        default_dtype_map = [
            0 if polynomial.num_inputs >= 1 else -1
        ] * polynomial.num_outputs
        dtypes = list(range(self.num_inputs)) + (
            default_dtype_map if output_dtype_map is None else output_dtype_map
        )
        operations = [list(o.buffers) for o, stp in polynomial.operations]
        num_paths = [stp.num_paths for o, stp in polynomial.operations]
        path_indices_start = [0] + list(
            accumulate(
                [stp.num_paths * stp.num_operands for o, stp in polynomial.operations]
            )
        )[:-1]
        path_coefficients_start = [0] + list(
            accumulate([stp.num_paths for o, stp in polynomial.operations])
        )[:-1]
        path_indices = [
            i for o, stp in polynomial.operations for p in stp.paths for i in p.indices
        ]
        path_coefficients = [
            float(p.coefficients) for o, stp in polynomial.operations for p in stp.paths
        ]
        # The descriptor goes to the backend once, here. Calls refer to it by this handle.
        self.handle = register_descriptor(
            name,
            operand_extent,
            self.num_inputs,
            self.num_outputs,
            buffer_dim,
            buffer_num_segments,
            dtypes,
            operations,
            num_paths,
            path_indices_start,
            path_coefficients_start,
            path_indices,
            path_coefficients,
        )
        # An exported program carries these, so that it runs in a process that did not build
        # this layer. The tensor is not a buffer: it stays out of the state dict.
        self.descriptor_text, self.output_layout = export_arguments(self.handle)

        self.BATCH_DIM_AUTO = BATCH_DIM_AUTO
        self.BATCH_DIM_SHARED = BATCH_DIM_SHARED
        self.BATCH_DIM_BATCHED = BATCH_DIM_BATCHED
        self.BATCH_DIM_INDEXED = BATCH_DIM_INDEXED

    def __reduce__(self):
        from cuequivariance_torch.primitives.segmented_polynomial import (
            SegmentedPolynomial,
        )

        return (
            SegmentedPolynomial,
            (
                self._polynomial_orig,
                "uniform_1d",
                self.math_dtype,
                self._output_dtype_map_orig,
                self.name,
                self._options_orig,
            ),
        )

    def forward(
        self,
        inputs: List[torch.Tensor],
        input_indices: Dict[int, torch.Tensor],
        output_shapes: Dict[int, torch.Tensor],
        output_indices: Dict[int, torch.Tensor],
    ):
        num_index = 0
        batch_dim = [self.BATCH_DIM_AUTO] * (self.num_inputs + self.num_outputs)
        index_buffer = [-1] * (self.num_inputs + self.num_outputs)
        tensors = list(inputs)

        if self.math_dtype is None:
            if inputs[0].dtype in [torch.float32, torch.float64]:
                math_dtype = inputs[0].dtype
            else:
                math_dtype = torch.float32
        else:
            math_dtype = self.math_dtype

        for idx_pos, idx_tensor in input_indices.items():
            batch_dim[idx_pos] = self.BATCH_DIM_INDEXED
            tensors.append(idx_tensor)
            index_buffer[idx_pos] = num_index
            num_index += 1
            index_buffer.append(inputs[idx_pos].shape[0])

        for idx_pos, idx_tensor in output_indices.items():
            batch_dim[idx_pos + self.num_inputs] = self.BATCH_DIM_INDEXED
            tensors.append(idx_tensor)
            index_buffer[idx_pos + self.num_inputs] = num_index
            num_index += 1
            torch._assert(
                idx_pos in output_shapes,
                "output shapes must be provided for output indices",
            )
            index_buffer.append(output_shapes[idx_pos].size(0))

        batch_size = self.BATCH_DIM_AUTO
        for idx_pos, idx_shape in output_shapes.items():
            if batch_dim[idx_pos + self.num_inputs] == self.BATCH_DIM_AUTO:
                if idx_shape.size(0) == 1:
                    batch_dim[idx_pos + self.num_inputs] = self.BATCH_DIM_SHARED
                else:
                    torch._assert(
                        batch_size == self.BATCH_DIM_AUTO
                        or batch_size == idx_shape.size(0),
                        "batch size must be auto or the output shape",
                    )
                    batch_dim[idx_pos + self.num_inputs] = self.BATCH_DIM_BATCHED
                    batch_size = idx_shape.size(0)

        return uniform_1d(
            self.handle,
            math_dtype,
            num_index,
            batch_dim,
            index_buffer,
            batch_size,
            tensors,
            self.descriptor_text if exporting() else None,
            self.output_layout if exporting() else None,
        )
