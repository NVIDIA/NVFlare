# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import runpy
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def generate_fixtures():
    repo_root = Path(__file__).resolve().parents[4]
    generator = repo_root / "skills/nvflare-fed-stats/evals/files/generate_csv.py"
    return runpy.run_path(str(generator))["generate"]


@pytest.mark.parametrize("fixture", ["patients-sample", "all"])
def test_existing_fixture_directory_is_preserved(tmp_path, generate_fixtures, fixture):
    existing = tmp_path / "patients-sample"
    existing.mkdir()
    marker = existing / "user-data.txt"
    marker.write_text("keep this file", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--overwrite"):
        generate_fixtures(tmp_path, fixture)

    assert marker.read_text(encoding="utf-8") == "keep this file"
    assert list(tmp_path.iterdir()) == [existing]


def test_explicit_overwrite_replaces_only_selected_fixture(tmp_path, generate_fixtures):
    for name in ("patients-sample", "patients-with-header"):
        path = tmp_path / name
        path.mkdir()
        (path / "marker.txt").write_text(name, encoding="utf-8")

    generate_fixtures(tmp_path, "patients-sample", overwrite=True)

    assert not (tmp_path / "patients-sample/marker.txt").exists()
    assert (tmp_path / "patients-sample/site-1/data.csv").is_file()
    assert (tmp_path / "patients-with-header/marker.txt").read_text(encoding="utf-8") == "patients-with-header"


@pytest.mark.parametrize("target_exists", [True, False])
def test_overwrite_rejects_symlinks_before_resetting_any_fixture(tmp_path, generate_fixtures, target_exists):
    output = tmp_path / "fixtures"
    first_fixture = output / "patients-with-header"
    first_fixture.mkdir(parents=True)
    marker = first_fixture / "marker.txt"
    marker.write_text("preserve the first fixture", encoding="utf-8")
    target = tmp_path / "outside"
    if target_exists:
        target.mkdir()
        (target / "marker.txt").write_text("preserve the target", encoding="utf-8")
    link = output / "patients-sample"
    link.symlink_to(target, target_is_directory=True)

    with pytest.raises(FileExistsError, match="symlink"):
        generate_fixtures(output, overwrite=True)

    assert marker.read_text(encoding="utf-8") == "preserve the first fixture"
    assert link.is_symlink() and link.resolve() == target.resolve()
    if target_exists:
        assert (target / "marker.txt").read_text(encoding="utf-8") == "preserve the target"
    else:
        assert not target.exists()
