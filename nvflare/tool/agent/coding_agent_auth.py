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

"""Select CLI credentials for one process. The CLIs own their saved logins."""

import os
import sys
from collections.abc import Callable, Mapping
from getpass import getpass
from pathlib import Path

CredentialProvider = Callable[[str], Mapping[str, str]]

_API_KEYS = {"codex": "CODEX_API_KEY", "claude": "ANTHROPIC_API_KEY"}
_CLAUDE_TOKENS = ("ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
# Also mask known keys for login-only agents, without forwarding them.
_CREDENTIALS = (
    *_API_KEYS.values(),
    "OPENAI_API_KEY",
    *_CLAUDE_TOKENS,
    "DEVIN_API_KEY",
    "MOONSHOT_API_KEY",
    "KIMI_API_KEY",
    "NVIDIA_API_KEY",
    "NV_INFERENCE_HUB_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)
_session_keys: dict[str, str] = {}


def _key_variable(provider: str) -> str:
    if provider not in _API_KEYS:
        raise ValueError("Choose codex or claude.")
    return _API_KEYS[provider]


def use_api_key(provider: str) -> None:
    """Prompt privately for a process-local key. Submit a blank value to clear the override."""
    variable = _key_variable(provider)
    key = getpass(f"{variable} (hidden): ").strip()
    if key:
        _session_keys[provider] = key
    else:
        _session_keys.pop(provider, None)


# Keep CLI logins, locale, TLS and the local Python runtime available without
# forwarding the notebook's database, cloud or other application credentials.
_RUNTIME_ENV = (
    "HOME USER LOGNAME SHELL USERPROFILE APPDATA LOCALAPPDATA SYSTEMROOT COMSPEC PATHEXT "
    "TMPDIR TMP TEMP LANG LC_ALL LC_CTYPE TZ XDG_CONFIG_HOME XDG_CACHE_HOME XDG_DATA_HOME "
    "SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE NODE_EXTRA_CA_CERTS VIRTUAL_ENV CUDA_VISIBLE_DEVICES "
    "HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE "
    "HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_DATASETS_CACHE"
).split()


def executable_path() -> str:
    """Use the kernel Python first. Relative entries would change meaning in a project directory."""
    dirs = os.environ.get("PATH", os.defpath).split(os.pathsep)
    return os.pathsep.join([str(Path(sys.executable).parent), *(d for d in dirs if os.path.isabs(d))])


def subprocess_env() -> dict[str, str]:
    """Minimal environment shared by agents, installers and local jobs."""
    env = {name: os.environ[name] for name in _RUNTIME_ENV if name in os.environ}
    # HF_HOME can also contain a saved token. Pass only the cache locations.
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        root = os.path.abspath(os.path.expanduser(hf_home))
        if "HUGGINGFACE_HUB_CACHE" not in env:
            env.setdefault("HF_HUB_CACHE", os.path.join(root, "hub"))
        env.setdefault("HF_DATASETS_CACHE", os.path.join(root, "datasets"))
    env["PATH"] = executable_path()
    # Use the same NVFLARE checkout as the kernel, without inheriting arbitrary import paths.
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    return env


def default_credentials(harness: str) -> dict[str, str]:
    """Supply only this CLI's overrides. An empty mapping leaves sign-in to the CLI."""
    if harness not in _API_KEYS:
        return {}
    variable = _API_KEYS[harness]
    if harness in _session_keys:
        return {variable: _session_keys[harness]}
    if harness == "codex":
        key = os.environ.get(variable) or os.environ.get("OPENAI_API_KEY")
        return {variable: key} if key else {}
    return {name: os.environ[name] for name in (variable, *_CLAUDE_TOKENS) if os.environ.get(name)}


def resolve_credentials(harness: str, credential_provider: CredentialProvider | None) -> dict[str, str]:
    """Resolve a trusted credential callback once per invocation. Keep its errors out of notebook output."""
    if credential_provider is None:
        return {}
    try:
        values = dict(credential_provider(harness))
        if all(
            isinstance(k, str) and k and "=" not in k and isinstance(v, str) and "\0" not in k + v
            for k, v in values.items()
        ):
            return values
    except Exception:
        # A secret manager's error may itself contain secrets.
        raise RuntimeError("Could not obtain agent credentials.") from None
    raise ValueError("Agent credentials must map environment variable names to strings.")


def redact(text: str, credentials: Mapping[str, str] | None = None) -> str:
    """Mask known provider credentials before displaying or retaining agent output."""
    secrets = {*_session_keys.values(), *(os.environ.get(name, "") for name in _CREDENTIALS)}
    if credentials:
        secrets.update(credentials.values())
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    return text
