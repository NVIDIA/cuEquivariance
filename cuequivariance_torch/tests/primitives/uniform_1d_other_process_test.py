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
"""uniform_1d layers whose compiled or exported code is run by another process.

The code that torch.compile and torch.export produce refers to the descriptor of a layer by its
handle, a number. These tests run that code in a process that did not produce it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from cuequivariance_torch._tests.utils import skip_if_method_unavailable

import cuequivariance as cue
import cuequivariance_torch as cuet

# The start of every child process. "small" and "large" are two layers with the same input,
# one 3D vector per row: "small" returns 9 numbers per row and "large" returns 16.
_COMMON = """
import json
import sys

import torch
from torch._dynamo.utils import counters

import cuequivariance as cue
import cuequivariance_torch as cuet

# torch.autograd.grad inside a compiled or exported module
torch._dynamo.allow_in_graph(torch.autograd.grad)
if hasattr(torch._dynamo.config, "trace_autograd_ops"):
    torch._dynamo.config.trace_autograd_ops = True

DEGREES = {"small": [0, 1, 2], "large": [0, 1, 2, 3]}


class WithGradient(torch.nn.Module):
    # the output, and the gradient of sum(output**2) with respect to the input
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        (y,) = self.layer([x])
        (gradient,) = torch.autograd.grad((y * y).sum(), x, create_graph=True)
        return y, gradient


def build(name, method):
    polynomial = cue.descriptors.spherical_harmonics(
        cue.SO3(1), DEGREES[name]
    ).polynomial
    layer = cuet.SegmentedPolynomial(
        polynomial, method=method, math_dtype=torch.float64
    )
    return WithGradient(layer).to("cuda")


def new_input():
    return torch.randn(5, 3, dtype=torch.float64, device="cuda", requires_grad=True)


def results(module, x):
    # the output and the gradient, then the gradient of each with respect to the input
    y, gradient = module(x)
    (first,) = torch.autograd.grad(y.sum(), x, retain_graph=True)
    (second,) = torch.autograd.grad(gradient.sum(), x)
    return y, gradient, first, second


def check(module, name):
    x = new_input()
    for got, want in zip(results(module, x), results(build(name, "naive"), x)):
        torch.testing.assert_close(got, want)
"""

# Builds the layers named on the command line, in that order. Compiles and checks each one,
# and prints how many times it took compiled code from the cache folder.
_COMPILE = (
    _COMMON
    + """
layers = {name: build(name, "uniform_1d") for name in sys.argv[1:]}
cache_hits = {}
for name, layer in layers.items():
    before = counters["aot_autograd"]["autograd_cache_hit"]
    check(torch.compile(layer, fullgraph=True), name)
    cache_hits[name] = counters["aot_autograd"]["autograd_cache_hit"] - before
print(json.dumps(cache_hits))
"""
)

# Exports "small" to a file, or loads the file and checks the program in it.
_EXPORT = (
    _COMMON
    + """
path, action = sys.argv[1:3]
if action == "save":
    layer = build("small", "uniform_1d")
    program = torch.export.export(layer, (new_input(),))
    torch.export.save(program, path)
else:
    program = torch.export.load(path)
    check(program.module(), "small")
"""
)


def _run(program, tmp_path, *arguments, **variables):
    """Run a program in a new process that imports the packages this process imported."""
    import cuequivariance_ops_torch

    env = dict(os.environ, **variables)
    packages = [cue, cuet, cuequivariance_ops_torch]
    parents = [str(Path(p.__file__).resolve().parents[1]) for p in packages]
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (*dict.fromkeys(parents), env.get("PYTHONPATH", "")) if p
    )
    result = subprocess.run(
        [sys.executable, "-c", program, *arguments],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_uniform_1d_compiled_layer_in_another_process(tmp_path):
    """Gradients and second-order gradients of compiled code that another process saved.

    torch.compile keeps compiled code in a folder on disk. A process that finds the code there
    runs it without tracing the backward pass of the layer again.
    """
    skip_if_method_unavailable("uniform_1d")
    cache = {
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "cache"),
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
    }

    first = json.loads(_run(_COMPILE, tmp_path, "small", **cache).splitlines()[-1])
    assert first["small"] == 0

    # This process builds and runs another layer first. "large" has the input shape of "small"
    # and must not get the code that the first process saved. "small" still gets it.
    second = json.loads(
        _run(_COMPILE, tmp_path, "large", "small", **cache).splitlines()[-1]
    )
    assert second["small"] > 0


def test_uniform_1d_exported_layer_in_another_process(tmp_path):
    """Gradients and second-order gradients of an exported program that another process saved.

    The process that loads the program builds no uniform_1d layer: the program carries the
    descriptor that it refers to.
    """
    skip_if_method_unavailable("uniform_1d")
    path = str(tmp_path / "small.pt2")
    _run(_EXPORT, tmp_path, path, "save")
    _run(_EXPORT, tmp_path, path, "load")
