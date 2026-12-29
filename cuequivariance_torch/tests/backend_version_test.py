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

import importlib.metadata
import subprocess
import sys

import pytest
from packaging.version import Version

import cuequivariance_torch as cuet


def _set_versions(monkeypatch, frontend, package, backend):
    def version(name):
        if name == package and backend is not None:
            return backend
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(cuet, "__version__", frontend)
    monkeypatch.setattr(importlib.metadata, "version", version)


@pytest.mark.parametrize(
    "frontend, backend",
    [
        ("0.15.0", None),
        ("0.15.0", "0.15.0"),
        ("0.15.0", "0.16.0.dev1"),
        ("0.16.0.dev1", "0.15.0"),
        ("0.16.0.dev1", "0.17.0.dev2"),
    ],
)
def test_optional_backend(monkeypatch, frontend, backend):
    _set_versions(monkeypatch, frontend, "cuequivariance-ops-torch-cu13", backend)
    cuet._check_backend_version()


@pytest.mark.parametrize(
    "package",
    [
        "cuequivariance-ops-torch-cu12",
        "cuequivariance-ops-torch-cu13",
        "cuequivariance-ops-torch",
    ],
)
@pytest.mark.parametrize("backend", ["0.14.1", "0.15.1", "0.15.0rc1"])
def test_mismatched_backend(monkeypatch, package, backend):
    _set_versions(monkeypatch, "0.15.0", package, backend)
    with pytest.raises(RuntimeError) as error:
        cuet._check_backend_version()
    assert "cuequivariance-torch 0.15.0" in str(error.value)
    assert f"{package} {backend}" in str(error.value)
    assert f"{package}==0.15.0" in str(error.value)


@pytest.mark.skipif(
    Version(cuet.__version__).is_devrelease,
    reason="Development builds allow mismatches",
)
def test_import_rejects_mismatch_before_loading_backend(tmp_path):
    # Simulate an installed wheel whose native extension would fail to load.
    dist = tmp_path / "cuequivariance_ops_torch_cu12-0.5.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Name: cuequivariance-ops-torch-cu12\nVersion: 0.5.1\n"
    )
    (tmp_path / "cuequivariance_ops_torch.py").write_text(
        'raise AssertionError("Unexpected backend import")'
    )
    result = subprocess.run(
        [sys.executable, "-c", "import cuequivariance_torch"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert f"RuntimeError: cuequivariance-torch {cuet.__version__}" in result.stderr
    assert "cuequivariance-ops-torch-cu12 0.5.1" in result.stderr
