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

"""Optional Pi sign-in for a single trusted Docker Sandbox in the notebook kernel."""

import getpass
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .coding_agent_auth import subprocess_env

_PROVIDER = "nvidia-inference"
_MODEL = "nvidia/moonshotai/kimi-k3"
_KEY = "NV_INFERENCE_HUB_API_KEY"
_CHECK = ("auth", "check", "--provider", _PROVIDER, "--model", _MODEL, "--no-refresh", "--json")
# A separate profile leaves the user's Pi catalog and saved logins untouched.
# Always send a supplied key to the NVIDIA Inference endpoint.
_CATALOG = {
    "providers": {
        _PROVIDER: {
            "baseUrl": "https://inference-api.nvidia.com/v1",
            "api": "openai-completions",
            "apiKey": f"${_KEY}",
            "authHeader": True,
            "models": [
                {
                    "id": _MODEL,
                    "reasoning": True,
                    "input": ["text"],
                    "contextWindow": 1000000,
                    "maxTokens": 131072,
                    "compat": {
                        "supportsStore": False,
                        "supportsDeveloperRole": False,
                        "supportsStrictMode": False,
                        "maxTokensField": "max_tokens",
                    },
                }
            ],
        }
    }
}


@dataclass(frozen=True)
class _Session:
    name: str
    workspace: Path
    sandbox_id: str
    flags: tuple[str, ...]
    key: str = field(repr=False)


_session: _Session | None = None


def _run(args, *, data=b"", env=None):
    try:
        return subprocess.run(
            args, input=data, cwd=Path.home(), env=env or subprocess_env(), capture_output=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("Could not check Pi sign-in. Check Docker and the Pi installation.") from None


def _check(command, *, read_key=False, env=None):
    # Only an explicit request to reuse a login needs to retrieve the API key.
    result = _run([*command, *_CHECK, *(["--credentials"] if read_key else [])], env=env)
    try:
        status = json.loads(result.stdout)
    except (UnicodeError, ValueError):
        status = None
    if not isinstance(status, dict) or status.get("provider") != _PROVIDER:
        raise RuntimeError("Pi could not check nvidia-inference. Check the sandbox and Pi version.")
    if result.returncode or status.get("status") != "ready":
        if status.get("status") in ("not_ready", "invalid"):
            return None
        raise RuntimeError("Pi sign-in check failed.")
    if not read_key:
        return True
    if status.get("authType") != "api_key" or not isinstance(status.get("credentials"), str):
        raise RuntimeError("Only an existing nvidia-inference API key can be reused.")
    return status["credentials"]


def _sandbox_command(sbx, name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Choose a local Docker Sandbox name.")
    return [sbx, "exec", "-w", "/tmp", name, "pi"]


def _sandboxes():
    result = _run(["sbx", "ls", "--json"])
    try:
        if not result.returncode:
            return {
                box["name"]: box
                for box in json.loads(result.stdout)["sandboxes"]
                if box.get("id") and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", box["name"])
            }
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    raise RuntimeError("Could not list Docker sandboxes. Check Docker and try again.")


def _sandbox_id(name, workspace, boxes=None):
    # A deleted sandbox can be replaced under the same name. Never reuse its session key.
    box = (_sandboxes() if boxes is None else boxes).get(name)
    if box and box.get("workspaces") == [str(workspace)]:
        return box["id"]
    raise RuntimeError("Check the selected Pi sandbox and shared folder. Run Set up Pi again.")


def pi_signed_in(name):
    """Query only Pi's local login status. Never return a credential or call a model."""
    return bool(_check(_sandbox_command("sbx", name)))


def _host_key():
    key = os.getenv(_KEY)
    host_pi = shutil.which("pi", path=subprocess_env()["PATH"])
    if not key and host_pi:
        key = _check([host_pi], read_key=True)
    return key


def pi_login_options(name, workspace):
    """List possible sources without starting them. Bind the choices to the displayed sandbox IDs."""
    workspace = Path(workspace).expanduser().resolve()
    boxes = _sandboxes()
    target_id = _sandbox_id(name, workspace, boxes)
    sources = {n: box["id"] for n, box in boxes.items() if n != name}

    def sign_in(*, from_sandbox=None, key=None):
        folder = os.getenv("NVFLARE_PI_WORKSPACE", "")
        if name != os.getenv("NVFLARE_PI_SANDBOX") or Path(folder).expanduser().resolve() != workspace:
            raise RuntimeError("Pi setup changed. Rerun the prompt cell.")
        current = _sandboxes()
        if _sandbox_id(name, workspace, current) != target_id:
            raise RuntimeError("The destination sandbox changed. Run Set up Pi again.")
        if from_sandbox is not None:
            if from_sandbox not in sources or current.get(from_sandbox, {}).get("id") != sources[from_sandbox]:
                raise RuntimeError("The source sandbox changed. Click Run with Pi again.")
            key = _check(_sandbox_command("sbx", from_sandbox), read_key=True)
        elif key is None:
            key = _host_key()
        if not key:
            raise ValueError("No NVIDIA Inference key found. Choose another login or enter an API key.")
        _set_session("sbx", name, workspace, target_id, key)

    return sorted(sources), sign_in


def sign_in_to_pi(*, from_sandbox=None):
    """Use the selected sandbox's login or supply a kernel-only key for its Pi runs."""
    global _session
    name = os.getenv("NVFLARE_PI_SANDBOX")
    folder = os.getenv("NVFLARE_PI_WORKSPACE")
    if not name or not folder or not Path(folder).expanduser().is_absolute() or not Path(folder).expanduser().is_dir():
        raise ValueError("Click Set up Pi first.")
    workspace = Path(folder).expanduser().resolve()
    if Path.home().resolve().is_relative_to(workspace):
        raise ValueError("Use a dedicated Pi workspace.")
    env = subprocess_env()
    sbx = shutil.which("sbx", path=env["PATH"])
    if not sbx:
        raise FileNotFoundError("Install Docker Sandboxes on the Jupyter host.")
    command = _sandbox_command(sbx, name)
    if _check(command):
        _session = None
        print(f"Using Pi's saved login in {name}. Rerun the prompt cell.")
        return

    sandbox_id = _sandbox_id(name, workspace)
    if _session and _session.sandbox_id == sandbox_id and not from_sandbox:
        print(f"Already signed in for this session in {name}. Rerun the prompt cell.")
        return
    if from_sandbox:
        key = _check(_sandbox_command(sbx, from_sandbox), read_key=True)
        if not key:
            raise ValueError("The specified sandbox has no nvidia-inference API key.")
    else:
        try:
            key = _host_key()
        except RuntimeError:
            # An incompatible host CLI must not block manual sign-in to the verified sandbox.
            key = None
        if not key:
            key = getpass.getpass(f"NVIDIA Inference API key for {name} (hidden, blank to cancel): ").strip()
    if not key:
        print("Pi sign-in cancelled.")
        return
    _set_session(sbx, name, workspace, sandbox_id, key)
    print(f"Pi has a session key for {name}. Rerun the prompt cell. Model access is checked on your first run.")


def _set_session(sbx, name, workspace, sandbox_id, key):
    global _session
    # The sandbox receives a non-secret model catalog. Only the Pi process gets the key by name.
    created = _run(
        [
            sbx,
            "exec",
            "-i",
            "-w",
            "/tmp",
            name,
            "sh",
            "-ec",
            'dir=$(mktemp -d /tmp/nvflare-pi.XXXXXXXXXX); cat > "$dir/models.json"; printf %s "$dir"',
        ],
        data=json.dumps(_CATALOG).encode(),
    )
    profile = created.stdout.decode(errors="replace").strip()
    if created.returncode or not re.fullmatch(r"/tmp/nvflare-pi\.[a-zA-Z0-9]+", profile):
        raise RuntimeError("Could not prepare the Pi session in Docker.")
    flags = ("-e", _KEY, "-e", f"PI_CODING_AGENT_DIR={profile}")
    if sandbox_id != _sandbox_id(name, workspace):
        raise RuntimeError("Pi sandbox changed during sign-in.")
    if not _check([sbx, "exec", *flags, "-w", "/tmp", name, "pi"], env={**subprocess_env(), _KEY: key}):
        raise RuntimeError("Pi did not recognize the supplied credential.")
    _session = _Session(name, workspace, sandbox_id, flags, key)


def pi_session(name, workspace):
    """Bind a temporary credential to its selected sandbox and shared folder only."""
    if not _session or (_session.name, _session.workspace) != (name, workspace):
        return (), None
    flags = _session.flags

    def credentials(_):
        if not _session or _session.flags != flags or _session.sandbox_id != _sandbox_id(name, workspace):
            raise RuntimeError("Pi sign-in changed. Rerun the prompt cell.")
        return {_KEY: _session.key}

    return flags, credentials
