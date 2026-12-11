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

import argparse
import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCAN_DIRS = ("nvflare", "examples", "integration", "research")


def _validate_help_string(help_text: str) -> None:
    parser = argparse.ArgumentParser(prog="probe")
    parser.add_argument("--probe", default="x", help=help_text)
    parser.format_help()


def test_argparse_help_strings_escape_percent():
    """Ensure argparse help strings escape literal '%' as '%%' for Python 3.14+."""
    errors = []
    for rel_dir in SCAN_DIRS:
        base = REPO_ROOT / rel_dir
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            code = py_file.read_text(encoding="utf-8", errors="replace")
            if "%" not in code or "add_argument" not in code:
                continue
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                ):
                    for kw in node.keywords:
                        if kw.arg == "help" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            try:
                                _validate_help_string(kw.value.value)
                            except (TypeError, ValueError) as exc:
                                rel = py_file.relative_to(REPO_ROOT)
                                errors.append(f"{rel}:{kw.lineno}: {exc} ({kw.value.value!r})")
    assert not errors, "Unescaped '%' in argparse add_argument(help=...):\n" + "\n".join(errors)
