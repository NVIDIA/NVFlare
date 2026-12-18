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

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

TEMPLATES = Path(__file__).resolve().parents[3] / "nvflare" / "lighter" / "templates"


def _credential_script(cloud):
    header = yaml.safe_load((TEMPLATES / "master_template.yml").read_text())["cloud_script_header"]
    launcher = yaml.safe_load((TEMPLATES / f"{cloud}_template.yml").read_text())[f"{cloud}_start_dsb_sh"]
    assert 'check_binary openssl "Please install it first."' in launcher
    start = launcher.index('echo "One initial user will be created')
    end_marker = "# Generate key pair" if cloud == "aws" else "az login --use-device-code"
    end = launcher.index(end_marker, start)
    return header + launcher[start:end] + '\nprintf "\\n%s\\n" "$credential"\n'


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("openssl"), reason="requires Bash and OpenSSL")
@pytest.mark.parametrize("cloud", ["aws", "azure"])
def test_dashboard_bootstrap_uses_random_256_bit_password(cloud):
    script = _credential_script(cloud)
    credentials = []
    for _ in range(2):
        result = subprocess.run(
            ["bash", "-c", script],
            input="admin@example.com\nexample_org\n",
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        credential = result.stdout.splitlines()[-1]
        assert re.fullmatch(r"admin@example\.com:[0-9a-f]{64}:example_org", credential)
        credentials.append(credential)
    assert credentials[0] != credentials[1]


@pytest.mark.skipif(not shutil.which("bash"), reason="requires Bash")
@pytest.mark.parametrize("cloud", ["aws", "azure"])
def test_dashboard_bootstrap_stops_if_random_source_fails(cloud, tmp_path):
    fake_openssl = tmp_path / "openssl"
    fake_openssl.write_text("#!/usr/bin/env bash\nexit 7\n")
    fake_openssl.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"

    result = subprocess.run(
        ["bash", "-c", _credential_script(cloud)],
        input="admin@example.com\nexample_org\n",
        text=True,
        capture_output=True,
        timeout=10,
        env=env,
    )
    assert result.returncode == 7
    assert "generating project admin password failed" in result.stdout
    assert "admin@example.com:" not in result.stdout
