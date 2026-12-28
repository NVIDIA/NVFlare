# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import copy
import importlib
import logging
import math
import os
import re
import shlex
import sys

from nvflare.apis.fl_constant import FLContextKey, SystemVarName
from nvflare.apis.job_def import ALL_SITES, SERVER_SITE_NAME, JobMetaKey
from nvflare.apis.job_launcher_spec import JobProcessArgs, JobProcessEnv

# Bootstrap credentials are delivered via the job process environment (JobProcessEnv),
# never rendered into command lines. See docs/design/job_process_credential_transport_design.md.
_CREDENTIAL_ARG_ENV_NAMES = {
    JobProcessArgs.AUTH_TOKEN: JobProcessEnv.AUTH_TOKEN,
    JobProcessArgs.TOKEN_SIGNATURE: JobProcessEnv.TOKEN_SIGNATURE,
    JobProcessArgs.SSID: JobProcessEnv.SSID,
}


def get_credential_env(job_args: dict) -> dict:
    """Map bootstrap credentials in JOB_PROCESS_ARGS to their env var names.

    Empty/None credential values are skipped so the job process parser fails loudly at
    startup instead of booting with a bogus credential.
    """
    result = {}
    for arg, env in _CREDENTIAL_ARG_ENV_NAMES.items():
        e = job_args.get(arg)
        if e and e[1]:
            result[env] = str(e[1])
    return result


def _job_args_str(job_args, arg_names) -> str:
    tokens = []
    for name in arg_names:
        e = job_args.get(name)
        if not e:
            continue
        n, v = e
        tokens.append(str(n))
        if name == JobProcessArgs.OPTIONS:
            # OPTIONS is a shell-encoded list of individual --set values.
            tokens.extend(shlex.split(v, comments=False))
        else:
            tokens.append(str(v))
    return shlex.join(tokens)


def get_client_job_args(include_exe_module=True, include_set_options=True):
    result = []
    if include_exe_module:
        result.append(JobProcessArgs.EXE_MODULE)

    result.extend(
        [
            JobProcessArgs.WORKSPACE,
            JobProcessArgs.STARTUP_DIR,
            JobProcessArgs.JOB_ID,
            JobProcessArgs.CLIENT_NAME,
            JobProcessArgs.PARENT_URL,
            JobProcessArgs.PARENT_CONN_SEC,
            JobProcessArgs.TARGET,
            JobProcessArgs.SCHEME,
            JobProcessArgs.STARTUP_CONFIG_FILE,
        ]
    )

    if include_set_options:
        result.append(JobProcessArgs.OPTIONS)

    return result


def generate_client_command(fl_ctx) -> str:
    job_args = fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)
    if not job_args:
        raise RuntimeError(f"missing {FLContextKey.JOB_PROCESS_ARGS} in FLContext")

    args_str = _job_args_str(job_args, get_client_job_args())
    return f"{shlex.quote(sys.executable)} {args_str}"


def get_server_job_args(include_exe_module=True, include_set_options=True):
    result = []
    if include_exe_module:
        result.append(JobProcessArgs.EXE_MODULE)

    result.extend(
        [
            JobProcessArgs.WORKSPACE,
            JobProcessArgs.STARTUP_CONFIG_FILE,
            JobProcessArgs.APP_ROOT,
            JobProcessArgs.JOB_ID,
            JobProcessArgs.PARENT_URL,
            JobProcessArgs.PARENT_CONN_SEC,
            JobProcessArgs.ROOT_URL,
            JobProcessArgs.SERVICE_HOST,
            JobProcessArgs.SERVICE_PORT,
        ]
    )

    if include_set_options:
        result.append(JobProcessArgs.OPTIONS)

    return result


def generate_server_command(fl_ctx) -> str:
    job_args = fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)
    if not job_args:
        raise RuntimeError(f"missing {FLContextKey.JOB_PROCESS_ARGS} in FLContext!")

    args_str = _job_args_str(job_args, get_server_job_args())
    return f"{shlex.quote(sys.executable)} {args_str}"


_LAUNCHER_MODE_KEYS = {"process", "docker", "k8s", "slurm"}

# Docker options that a job may supply. Keep this list explicit: Docker SDK
# containers.run() accepts many host-isolation and privilege controls that must
# remain site-owned. ``entrypoint`` is allowed only after local BYOC
# authorization; DockerJobLauncher enforces the locally derived BYOC marker.
DOCKER_JOB_BYOC_KEYS = frozenset({"image", "python_path", "entrypoint"})
DOCKER_JOB_CONTAINER_KWARGS = frozenset({"entrypoint", "shm_size"})

_DOCKER_SHM_SIZE_PATTERN = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:[bB]|[kKmMgG](?:[bB])?)?$")
_DOCKER_SHM_SIZE_UNITS = {"b": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}
_DOCKER_MAX_SHM_SIZE = (1 << 63) - 1


def _is_non_negative_int(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _is_string_or_none(value) -> bool:
    return value is None or isinstance(value, str)


def _is_non_empty_string(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_valid_entrypoint(value) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, list) and bool(value) and all(isinstance(arg, str) and arg.strip() for arg in value)


def _docker_shm_size_to_bytes(value: str):
    """Parse the canonical subset of Docker byte-size strings accepted from jobs."""
    if not _DOCKER_SHM_SIZE_PATTERN.fullmatch(value):
        return None

    normalized = value.lower()
    if normalized.endswith("b"):
        normalized = normalized[:-1]
    if normalized and normalized[-1] in "kmg":
        unit = normalized[-1]
        amount = normalized[:-1]
    else:
        unit = "b"
        amount = normalized

    try:
        size = int(float(amount) * _DOCKER_SHM_SIZE_UNITS[unit])
    except (OverflowError, ValueError):
        return None
    return size if size <= _DOCKER_MAX_SHM_SIZE else None


def _is_valid_shm_size(value) -> bool:
    if _is_non_negative_int(value):
        return value <= _DOCKER_MAX_SHM_SIZE
    return isinstance(value, str) and _docker_shm_size_to_bytes(value) is not None


# Keep the allowlist and its value checks coupled so a new job-controlled
# option cannot be added without specifying how its value is validated.
_DOCKER_JOB_LAUNCHER_OPTION_VALIDATORS = {
    "image": (_is_string_or_none, "must be a string or null"),
    "python_path": (_is_non_empty_string, "must be a non-empty string"),
    "entrypoint": (
        _is_valid_entrypoint,
        "must be a non-empty string or a non-empty list of non-empty strings",
    ),
    "num_of_gpus": (_is_non_negative_int, "must be an integer greater than or equal to 0"),
    "shm_size": (
        _is_valid_shm_size,
        "must be a non-negative integer or decimal byte-size string within Docker's signed 64-bit limit",
    ),
}
DOCKER_JOB_LAUNCHER_KEYS = frozenset(_DOCKER_JOB_LAUNCHER_OPTION_VALIDATORS)


def validate_docker_job_launcher_spec(docker_spec: dict, label: str) -> None:
    """Validate the Docker options that a job is allowed to control."""
    if not isinstance(docker_spec, dict):
        raise ValueError(f"{label} must be a dict")

    unsupported = sorted(set(docker_spec) - DOCKER_JOB_LAUNCHER_KEYS, key=str)
    if unsupported:
        raise ValueError(
            f"{label} contains unsupported job-controlled Docker option(s) {unsupported}; "
            f"allowed options: {sorted(DOCKER_JOB_LAUNCHER_KEYS)}"
        )

    for field, value in docker_spec.items():
        validator, error = _DOCKER_JOB_LAUNCHER_OPTION_VALIDATORS[field]
        if not validator(value):
            raise ValueError(f"{label} field '{field}' {error}")


PORTABLE_RESOURCE_DEFAULT_KEY = "@default"
PORTABLE_RESOURCE_KEYS = ("num_of_gpus", "num_of_cpus", "memory")
_PORTABLE_MEMORY_PATTERN = re.compile(r"^([1-9][0-9]*)(Mi|Gi|Ti)$")
_MEMORY_UNIT_TO_MIB = {"Mi": 1, "Gi": 1024, "Ti": 1024 * 1024}
_PORTABLE_NATIVE_RESOURCE_KEYS = {
    "docker": {
        "num_of_gpus": {"device_requests", "num_of_gpus"},
        "num_of_cpus": {"nano_cpus"},
        "memory": {"mem_limit"},
    },
    "k8s": {
        "num_of_gpus": {"num_of_gpus"},
        "num_of_cpus": {"cpu", "cpu_request"},
        "memory": {"memory", "memory_request"},
    },
    "slurm": {"num_of_cpus": {"cpus_per_node"}, "memory": {"mem_per_node"}},
}


def get_site_launcher_spec(site_spec, mode):
    """Extract the launcher-mode portion of a single site's resource spec.

    New nested format: ``{mode: {...}}`` — returns the inner dict for *mode*.
    Legacy flat format: ``{num_of_gpus: ...}`` — treated as process mode for
    backward compatibility; Docker, K8s, and Slurm modes receive an empty spec.
    """
    site_spec = site_spec or {}
    if any(k in site_spec for k in _LAUNCHER_MODE_KEYS):
        return site_spec.get(mode, {})
    return site_spec if mode == "process" else {}


def get_launcher_resource_spec(job_meta, site_name, mode):
    """Extract the launcher-mode resource spec for a site from full job meta."""
    resource_spec = job_meta.get(JobMetaKey.RESOURCE_SPEC.value, {}) or {}
    return get_site_launcher_spec(resource_spec.get(site_name), mode)


def _validate_portable_values(resource_spec: dict, label: str) -> None:
    num_gpus = resource_spec.get("num_of_gpus")
    if "num_of_gpus" in resource_spec and (isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus < 0):
        raise ValueError(f"{label}.num_of_gpus must be an integer greater than or equal to 0")

    num_cpus = resource_spec.get("num_of_cpus")
    if "num_of_cpus" in resource_spec and (isinstance(num_cpus, bool) or not isinstance(num_cpus, int) or num_cpus < 1):
        raise ValueError(f"{label}.num_of_cpus must be an integer greater than or equal to 1")

    memory = resource_spec.get("memory")
    if "memory" in resource_spec and (not isinstance(memory, str) or not _PORTABLE_MEMORY_PATTERN.fullmatch(memory)):
        raise ValueError(f"{label}.memory must be a positive integer followed by Mi, Gi, or Ti")


def validate_portable_resource_spec(resource_spec: dict) -> None:
    """Validate portable resource fields without restricting site-specific custom resources."""
    if not resource_spec:
        return

    default_spec = resource_spec.get(PORTABLE_RESOURCE_DEFAULT_KEY)
    if default_spec is not None:
        unknown = set(default_spec) - set(PORTABLE_RESOURCE_KEYS)
        if unknown:
            raise ValueError(
                f"resource_spec['{PORTABLE_RESOURCE_DEFAULT_KEY}'] contains unsupported field(s): {sorted(unknown)}"
            )
        _validate_portable_values(default_spec, f"resource_spec['{PORTABLE_RESOURCE_DEFAULT_KEY}']")

    has_default = default_spec is not None
    for site_name, site_spec in resource_spec.items():
        if site_name == PORTABLE_RESOURCE_DEFAULT_KEY:
            continue
        effective_site_spec = get_site_launcher_spec(site_spec, "process") if has_default else site_spec
        if not has_default and any(key in site_spec for key in _LAUNCHER_MODE_KEYS):
            # Preserve legacy nested resource_spec behavior unless @default opts in
            # to the new portable resolution contract.
            continue
        _validate_portable_values(effective_site_spec, f"resource_spec['{site_name}']")


def resolve_site_resource_spec(job_meta: dict, site_name: str) -> dict:
    """Resolve default and site-specific resources without mutating job metadata."""
    resource_spec = job_meta.get(JobMetaKey.RESOURCE_SPEC.value, {}) or {}
    default_spec = resource_spec.get(PORTABLE_RESOURCE_DEFAULT_KEY) or {}
    site_spec = get_site_launcher_spec(resource_spec.get(site_name), "process")
    return {**default_spec, **site_spec}


def validate_cj_resource_spec(spec):
    """CJ budgets use portable quantities; CPU shares may be fractional."""
    if not isinstance(spec, dict):
        raise ValueError("cj_resource_spec must be a dictionary keyed by site or @default")
    allowed = set(PORTABLE_RESOURCE_KEYS) | {"mem_per_gpu_in_GiB"}
    for site, values in spec.items():
        if not isinstance(site, str) or not site or site == SERVER_SITE_NAME or not isinstance(values, dict):
            raise ValueError("cj_resource_spec requires client-site dictionaries")
        if set(values) - allowed:
            raise ValueError(f"cj_resource_spec['{site}'] contains unsupported fields: {sorted(set(values) - allowed)}")
        _validate_portable_values(
            {key: value for key, value in values.items() if key != "num_of_cpus"}, f"cj_resource_spec['{site}']"
        )
        for key in ("num_of_cpus", "mem_per_gpu_in_GiB"):
            if key not in values:
                continue
            value = values[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (isinstance(value, float) and not math.isfinite(value))
            ):
                raise ValueError(f"cj_resource_spec['{site}'].{key} must be finite")
            if value < 0 or (key == "num_of_cpus" and value == 0):
                raise ValueError(f"cj_resource_spec['{site}'].{key} must be positive (GPU memory may be zero)")


def normalize_cj_resource_spec(meta, task_sites):
    """Bind CJ budgets to task sites derived from actual client app configs.

    Empty site entries are meaningful: they select site-owned CJ defaults and
    prevent the compute resource_spec from becoming a whole-job reservation.
    Neither a default block nor an unrelated site can opt a resident CJ out of
    its compute admission requirements.
    """
    task_sites = set(task_sites) - {SERVER_SITE_NAME}
    spec = copy.deepcopy(meta.get(JobMetaKey.CJ_RESOURCE_SPEC.value, {}))
    validate_cj_resource_spec(spec)
    for site in spec:
        if site != PORTABLE_RESOURCE_DEFAULT_KEY and site not in task_sites and ALL_SITES not in task_sites:
            raise ValueError(f"cj_resource_spec['{site}'] requires a task-lifetime client app")
    if not task_sites:
        if spec:
            raise ValueError("cj_resource_spec requires a task-lifetime client app")
        meta.pop(JobMetaKey.CJ_RESOURCE_SPEC.value, None)
        return
    for site in task_sites:
        spec.setdefault(site, {})
    meta[JobMetaKey.CJ_RESOURCE_SPEC.value] = spec


def has_cj_resource_spec(meta, site_name):
    spec = meta.get(JobMetaKey.CJ_RESOURCE_SPEC.value) or {}
    return site_name != SERVER_SITE_NAME and (site_name in spec or ALL_SITES in spec)


def validate_cj_execution_lifetime(meta, site_name, execution_lifetime):
    """Bind CJ-only admission to the locally resolved client execution mode."""
    if has_cj_resource_spec(meta, site_name) and execution_lifetime != "task":
        raise ValueError("cj_resource_spec requires resolved client execution_lifetime='task'")


def get_cj_resource_spec(meta, site_name):
    """Resolve the independent CJ budget, without inheriting compute fields."""
    spec = meta.get(JobMetaKey.CJ_RESOURCE_SPEC.value) or {}
    validate_cj_resource_spec(spec)
    if not has_cj_resource_spec(meta, site_name):
        return {}
    return {**spec.get(PORTABLE_RESOURCE_DEFAULT_KEY, {}), **spec.get(ALL_SITES, {}), **spec.get(site_name, {})}


def get_resource_manager_spec(job_meta: dict, site_name: str) -> dict:
    """Return resources enforced by the site's NVIDIA FLARE resource manager."""
    if has_cj_resource_spec(job_meta, site_name):
        result = {
            key: value
            for key, value in get_cj_resource_spec(job_meta, site_name).items()
            if key not in ("num_of_cpus", "memory")
        }
        if not result.get("num_of_gpus"):
            result.pop("num_of_gpus", None)
            result.pop("mem_per_gpu_in_GiB", None)
        return result
    return get_compute_resource_manager_spec(job_meta, site_name)


def get_compute_resource_manager_spec(job_meta: dict, site_name: str) -> dict:
    """Resolve workload RM fields independently of the CJ reservation budget."""
    resource_spec = job_meta.get(JobMetaKey.RESOURCE_SPEC.value, {}) or {}
    site_spec = resource_spec.get(site_name) or {}
    if PORTABLE_RESOURCE_DEFAULT_KEY not in resource_spec and any(key in site_spec for key in _LAUNCHER_MODE_KEYS):
        result = dict(get_site_launcher_spec(site_spec, "process"))
    else:
        resolved = resolve_site_resource_spec(job_meta, site_name)
        result = {key: value for key, value in resolved.items() if key not in ("num_of_cpus", "memory")}
    if result.get("num_of_gpus") == 0:
        result.pop("num_of_gpus")
        result.pop("mem_per_gpu_in_GiB", None)
    return result


def get_portable_resource_spec(job_meta: dict, site_name: str) -> dict:
    """Return the portable fields that launchers must enforce for a site."""
    resource_spec = job_meta.get(JobMetaKey.RESOURCE_SPEC.value, {}) or {}
    site_spec = resource_spec.get(site_name) or {}
    if PORTABLE_RESOURCE_DEFAULT_KEY in resource_spec:
        resolved = resolve_site_resource_spec(job_meta, site_name)
    elif any(key in site_spec for key in _LAUNCHER_MODE_KEYS):
        # Legacy nested specs are launcher-specific, not portable.
        resolved = {}
    else:
        resolved = site_spec
    portable = {key: resolved[key] for key in PORTABLE_RESOURCE_KEYS if key in resolved}
    _validate_portable_values(portable, f"resource_spec for site '{site_name}'")
    return portable


def portable_memory_to_mib(memory: str) -> int:
    """Convert a validated portable memory value to an exact MiB count."""
    match = _PORTABLE_MEMORY_PATTERN.fullmatch(memory) if isinstance(memory, str) else None
    if not match:
        raise ValueError("memory must be a positive integer followed by Mi, Gi, or Ti")
    value, unit = match.groups()
    return int(value) * _MEMORY_UNIT_TO_MIB[unit]


def portable_memory_to_bytes(memory: str) -> int:
    return portable_memory_to_mib(memory) * 1024 * 1024


def _validate_legacy_nested_gpu_consistency(job_meta: dict, site_name: str, resource_spec: dict) -> None:
    """Keep legacy process GPU admission consistent with the effective launcher request."""
    site_spec = resource_spec.get(site_name) or {}
    if not any(key in site_spec for key in _LAUNCHER_MODE_KEYS):
        return

    process_spec = get_site_launcher_spec(site_spec, "process")
    if "num_of_gpus" not in process_spec:
        return
    reserved_gpus = process_spec["num_of_gpus"]

    launcher_specs = {mode: get_job_launcher_spec(job_meta, site_name, mode) for mode in ("docker", "k8s", "slurm")}
    docker_spec = launcher_specs["docker"]
    if "device_requests" in docker_spec:
        raise ValueError(
            f"legacy process num_of_gpus conflicts with launcher_spec docker field 'device_requests' "
            f"for site '{site_name}'"
        )

    for mode in ("docker", "k8s"):
        launcher_spec = launcher_specs[mode]
        if "num_of_gpus" in launcher_spec and launcher_spec["num_of_gpus"] != reserved_gpus:
            raise ValueError(
                f"legacy process num_of_gpus ({reserved_gpus}) must match launcher_spec {mode} "
                f"num_of_gpus ({launcher_spec['num_of_gpus']}) for site '{site_name}'"
            )

    slurm_spec = launcher_specs["slurm"]
    nodes = slurm_spec.get("nodes", 1)
    gpus_per_node = slurm_spec.get("gpus_per_node")
    if all(isinstance(value, int) and not isinstance(value, bool) for value in (reserved_gpus, nodes, gpus_per_node)):
        launched_gpus = nodes * gpus_per_node
        if launched_gpus != reserved_gpus:
            raise ValueError(
                f"legacy process num_of_gpus ({reserved_gpus}) must match launcher_spec slurm total GPUs "
                f"({launched_gpus}) for site '{site_name}'"
            )


def validate_portable_resource_conflicts(job_meta: dict) -> None:
    """Reject simultaneous portable and equivalent launcher-native resource fields."""
    resource_spec = job_meta.get(JobMetaKey.RESOURCE_SPEC.value, {}) or {}
    launcher_spec = job_meta.get(JobMetaKey.JOB_LAUNCHER_SPEC.value, {}) or {}
    site_names = (set(resource_spec) - {PORTABLE_RESOURCE_DEFAULT_KEY}) | (set(launcher_spec) - {"default"})
    for site_name in site_names:
        _validate_legacy_nested_gpu_consistency(job_meta, site_name, resource_spec)
        site_spec = resource_spec.get(site_name) or {}
        process_spec = get_site_launcher_spec(site_spec, "process")
        has_legacy_process_gpu = any(key in site_spec for key in _LAUNCHER_MODE_KEYS) and "num_of_gpus" in process_spec
        portable = get_portable_resource_spec(job_meta, site_name)
        for mode, portable_to_native in _PORTABLE_NATIVE_RESOURCE_KEYS.items():
            native = get_job_launcher_spec(job_meta, site_name, mode)
            for portable_key, native_keys in portable_to_native.items():
                conflicts = sorted(native_keys & set(native)) if portable_key in portable else []
                if portable_key == "num_of_gpus" and conflicts == ["num_of_gpus"] and has_legacy_process_gpu:
                    continue
                if conflicts:
                    raise ValueError(
                        f"portable resource '{portable_key}' conflicts with launcher_spec {mode} field(s) "
                        f"{conflicts} for site '{site_name}'"
                    )

    default_portable = resource_spec.get(PORTABLE_RESOURCE_DEFAULT_KEY) or {}
    default_launcher = launcher_spec.get("default") or {}
    for mode, portable_to_native in _PORTABLE_NATIVE_RESOURCE_KEYS.items():
        native = default_launcher.get(mode) or {}
        for portable_key, native_keys in portable_to_native.items():
            conflicts = sorted(native_keys & set(native)) if portable_key in default_portable else []
            if conflicts:
                raise ValueError(
                    f"portable resource '{portable_key}' conflicts with launcher_spec {mode} field(s) "
                    f"{conflicts} in the default blocks"
                )


_LAUNCHER_SPEC_DEFAULT_KEY = "default"

# "default" is the only reserved top-level key in launcher_spec. Every other
# top-level key is treated as a site name. A typo such as "defaults" would be
# silently accepted as a site name and never matched during resolution.
_LAUNCHER_SPEC_RESERVED_KEYS = {_LAUNCHER_SPEC_DEFAULT_KEY}


def _validate_launcher_spec(launcher_spec: dict) -> list:
    """Return top-level keys that look like misspellings of a reserved token.

    Reserved keys (_LAUNCHER_SPEC_RESERVED_KEYS) are skipped. All other keys
    are treated as site names. A key whose sub-keys are all valid launcher modes
    but whose name closely resembles a reserved token is flagged so callers can
    warn the user before resolution silently ignores it.
    """
    suspicious = []
    for key in launcher_spec:
        if key in _LAUNCHER_SPEC_RESERVED_KEYS:
            continue
        value = launcher_spec[key]
        if not isinstance(value, dict):
            continue
        # Flag keys whose sub-keys look like launcher modes (i.e. look like a
        # site block) but whose name is a near-match for a reserved token.
        if set(value.keys()) <= _LAUNCHER_MODE_KEYS:
            for reserved in _LAUNCHER_SPEC_RESERVED_KEYS:
                if key != reserved and (key.startswith(reserved) or reserved.startswith(key)):
                    suspicious.append(key)
    return suspicious


def get_job_launcher_spec(job_meta, site_name, mode):
    """Get launcher-specific config for a site/mode.

    Resolution order:
    1. Merge launcher_spec["default"][mode] with launcher_spec[site][mode] (site wins).
    2. Fall back to get_launcher_resource_spec (nested resource_spec backward compat) when
       neither launcher_spec["default"][mode] nor launcher_spec[site][mode] is present —
       even if launcher_spec exists for other sites or modes.

    Returns a dict for the given mode, or an empty dict if not specified.
    """
    launcher_spec = job_meta.get(JobMetaKey.JOB_LAUNCHER_SPEC.value, {}) or {}
    for bad_key in _validate_launcher_spec(launcher_spec):
        logging.getLogger(__name__).warning(
            f"launcher_spec key '{bad_key}' looks like a misspelling of the reserved key "
            f"'{_LAUNCHER_SPEC_DEFAULT_KEY}' and will be treated as a site name, not a default block."
        )
    default_spec = (launcher_spec.get(_LAUNCHER_SPEC_DEFAULT_KEY) or {}).get(mode) or {}
    site_spec = (launcher_spec.get(site_name) or {}).get(mode)
    if default_spec or site_spec is not None:
        return {**default_spec, **(site_spec or {})}
    return get_launcher_resource_spec(job_meta, site_name, mode)


def _launcher_spec_has_byoc(mode: str, spec: dict) -> bool:
    if not isinstance(spec, dict):
        return False
    byoc_keys = DOCKER_JOB_BYOC_KEYS if mode == "docker" else {"image", "python_path"}
    if any(key in spec for key in byoc_keys - {"image"}):
        return True
    if spec.get("image"):
        return True
    return mode == "slurm" and spec.get("additional_node_command") is not None


def has_byoc_launcher_spec(job_meta: dict, site_name: str = None) -> bool:
    """Return whether job-controlled launcher content makes this a BYOC job.

    When ``site_name`` is provided, launcher defaults and site overrides are
    resolved exactly as they are during deployment. Without a site name, all
    submitted launcher blocks are inspected so server-side validation cannot
    miss BYOC content intended for any participant.
    """
    modes = ("docker", "k8s", "slurm")
    if site_name is not None:
        return any(_launcher_spec_has_byoc(mode, get_job_launcher_spec(job_meta, site_name, mode)) for mode in modes)

    launcher_spec = job_meta.get(JobMetaKey.JOB_LAUNCHER_SPEC.value, {}) or {}
    if isinstance(launcher_spec, dict):
        for site_spec in launcher_spec.values():
            if isinstance(site_spec, dict):
                for mode in modes:
                    if _launcher_spec_has_byoc(mode, site_spec.get(mode, {})):
                        return True

    resource_spec = job_meta.get(JobMetaKey.RESOURCE_SPEC.value, {}) or {}
    if isinstance(resource_spec, dict):
        for site_spec in resource_spec.values():
            if isinstance(site_spec, dict):
                for mode in modes:
                    if _launcher_spec_has_byoc(mode, get_site_launcher_spec(site_spec, mode)):
                        return True
    return False


def add_custom_dir_to_path(app_custom_folder, new_env):
    """Util method to add app_custom_folder into the sys.path and carry into the child process."""
    sys_path = copy.copy(sys.path)
    sys_path.append(app_custom_folder)
    new_env[SystemVarName.PYTHONPATH] = os.pathsep.join(sys_path)


def refresh_custom_dir_import_path(app_custom_folder):
    """Refresh import state after a job custom dir is created post-interpreter startup."""
    if not app_custom_folder:
        return
    if not os.path.isdir(app_custom_folder):
        logging.getLogger(__name__).debug(
            "refresh_custom_dir_import_path: custom dir not found, skipping: %s", app_custom_folder
        )
        return
    if app_custom_folder not in sys.path:
        sys.path.append(app_custom_folder)
    importlib.invalidate_caches()
