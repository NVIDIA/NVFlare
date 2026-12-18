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

"""Validate build inputs and resolve project configuration."""

import copy
import ipaddress
import json
import os
import re
import struct
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse, urlsplit, urlunsplit

import yaml

from ..artifacts.bundle import load_public_keys
from ..common.contracts import (
    DEFAULT_EXPIRY_WARNING_SECONDS,
    HEADER_BYTES,
    PLATFORMS,
    STORAGE_PROFILE,
    minimum_proof_lifetime,
)
from ..common.errors import BuildError, ConfigurationError, require, require_config
from ..common.gpu_claims import NVREMOTE_CLAIMS_VERSION, REMOTE_CLAIMS_VERSION, nras_claims_version
from ..common.io import canonical, digest_file, read_json
from ..common.references import validate_references
from ..common.services import validate_service
from ..common.validation import DEFAULT_CAPABILITIES, DEFAULT_PIDS_LIMIT, capabilities, cidrs, ports, validate_nfs_mount
from ..common.versions import GUEST_COMPONENTS_SELECTOR_COMMIT, NVAT_COMMIT, TRUSTEE_COMMIT, TRUSTEE_NVREMOTE_COMMIT
from .provisioning import DEFAULT_TIME_SERVERS, validate_apt_repositories, validate_time_servers

PRIVATE_KEY_MARKERS = (
    b"-----BEGIN PRIVATE KEY-----",
    b"-----BEGIN ENCRYPTED PRIVATE KEY-----",
    b"-----BEGIN RSA PRIVATE KEY-----",
    b"-----BEGIN EC PRIVATE KEY-----",
    b"-----BEGIN DSA PRIVATE KEY-----",
    b"-----BEGIN OPENSSH PRIVATE KEY-----",
)


NVAT_SHARED_LIBRARY = b"libnvat.so.1"


SOURCE = Path(__file__).resolve().parents[2]


INPUTS = SOURCE / "inputs"


# Minimum NVAT 3.0 claims. `secboot` and `dbgstat` are the confidential
# computing gate. The remaining claims bind the result to the fresh nonce and
# verified report, driver RIM, vBIOS RIM, certificate chains, and measurements.
GPU_CERTIFICATE_RULES = {
    "x-nvidia-cert-status": "valid",
    "x-nvidia-cert-ocsp-status": "good",
    "x-nvidia-cert-ocsp-nonce-matches": True,
    "x-nvidia-cert-ocsp-response-valid": True,
}


GPU_REQUIRED_CLAIMS = {
    "secboot": True,
    "dbgstat": "disabled",
    "measres": "success",
    "x-nvidia-gpu-arch-check": True,
    "x-nvidia-gpu-attestation-report-cert-chain": GPU_CERTIFICATE_RULES,
    "x-nvidia-gpu-attestation-report-cert-chain-fwid-match": True,
    "x-nvidia-gpu-attestation-report-parsed": True,
    "x-nvidia-gpu-attestation-report-nonce-match": True,
    "x-nvidia-gpu-attestation-report-signature-verified": True,
    "x-nvidia-gpu-driver-rim-fetched": True,
    "x-nvidia-gpu-driver-rim-cert-chain": GPU_CERTIFICATE_RULES,
    "x-nvidia-gpu-driver-rim-signature-verified": True,
    "x-nvidia-gpu-driver-rim-measurements-available": True,
    "x-nvidia-gpu-driver-rim-version-match": True,
    "x-nvidia-gpu-vbios-rim-fetched": True,
    "x-nvidia-gpu-vbios-rim-cert-chain": GPU_CERTIFICATE_RULES,
    "x-nvidia-gpu-vbios-rim-signature-verified": True,
    "x-nvidia-gpu-vbios-rim-measurements-available": True,
    "x-nvidia-gpu-vbios-rim-version-match": True,
    "x-nvidia-gpu-vbios-index-no-conflict": True,
}


# Current NRAS v3 responses can omit these descriptive schema claims. RIM
# signatures, chains, versions and measurements above remain mandatory.
GPU_CLAIMS_IF_PRESENT = {
    "x-nvidia-device-type": "gpu",
    "x-nvidia-ver": "3.0",
    "x-nvidia-gpu-driver-rim-schema-validated": True,
    "x-nvidia-gpu-vbios-rim-schema-validated": True,
}


DEFAULT_PACKAGES = [
    "python3=3.14.3-0ubuntu2",
    "python3-yaml=6.0.3-1build1",
    "python3-cryptography=46.0.5-1ubuntu2.2",
    "initramfs-tools=0.151ubuntu1",
    "cryptsetup-bin=2:2.8.4-1ubuntu4",
    "nfs-common=1:2.8.5-1ubuntu1",
    "nftables=1.1.6-1",
    "e2fsprogs=1.47.2-3ubuntu4",
    "dmsetup=2:1.02.205-2ubuntu3",
    "iproute2=6.19.0-1ubuntu1.1",
    "chrony=4.8-2ubuntu1",
    "docker.io=29.1.3-0ubuntu4.1",
    "containerd=2.2.2-0ubuntu1.1",
    "linux-image-7.0.0-31-generic=7.0.0-31.31",
    "linux-modules-7.0.0-31-generic=7.0.0-31.31",
]


PROFILE_DEFAULTS = {
    "profile_version": "cpu-2026.09-r5",
    # The checked-in pins are a buildable candidate, not a production claim.
    # A site sets this only in a newly qualified profile version.
    "production_ready": False,
    "guest_release": "26.04",
    "gpu": "none",
    "gpu_count": 1,
    # SINGLE_SOCKET is rejected by otherwise capable SNP host stacks such as
    # QEMU 9.2.1/kernel 6.14. Enable it only in a separately qualified profile.
    "snp_single_socket": False,
    "base_image": str(INPUTS / "ubuntu-26.04-server-cloudimg-amd64.img"),
    "build_firmware": "/usr/share/ovmf/OVMF.fd",
    "build_user": "ubuntu",
    "root_drive_size": 8,
    "vcpus": 4,
    "memory_gib": 8,
    "vault_header_bytes": HEADER_BYTES,
    "vault_storage_profile": STORAGE_PROFILE,
    # Read the whole authenticated vault before the first mount. Every later read
    # is still authenticated; large vaults may disable this measured pre-scan.
    "vault_prescan": True,
    # Explicit NTS time sources replace the distribution pools and DHCP-supplied
    # servers. None keeps the packaged chrony configuration.
    "time_servers": list(DEFAULT_TIME_SERVERS),
    "kernel_version": "7.0.0-31-generic",
    "python_version": "3.14.3-0ubuntu2",
    "docker_version": "29.1.3-0ubuntu4.1",
    "containerd_version": "2.2.2-0ubuntu1.1",
    "cryptsetup_version": "2:2.8.4-1ubuntu4",
    "gpu_attestation_library": str(INPUTS / "libnvat.so.1"),
    "gpu_attestation_provenance": str(INPUTS / "nvat_build.json"),
    "required_system_packages": DEFAULT_PACKAGES,
    # Unmodified CoCo v0.23.0 / Trustee v0.22.0.
    "trustee_commit": TRUSTEE_COMMIT,
    "kbs_url": "https://trustee.example.org:8443",
    "kbs_cert": str(INPUTS / "kbs-ca.pem"),
    "as_public_key": str(INPUTS / "as-public.pem"),
    "token_algorithm": "ES256",
    "token_issuer": "CoCo-Attestation-Service",
    # CoCo guests omit a selector and continue to use Trustee's default policy.
    # Bare-metal CVMs select a profile-specific policy in the same instance.
    "attestation_policy_selector": "cvm-default",
    "attestation_policy_id": "cvm-default",
    "attestation_policy": str(SOURCE / "config/attestation_policy.rego"),
    "reference_values": str(INPUTS / "approved-tcb-references.json"),
    "bootstrap_egress": [443, 8443],
    "platforms": {
        "amd_sev_snp": {
            "enabled": True,
            "attester": "snp",
            "firmware": "/usr/share/ovmf/OVMF.amdsev.fd",
            "kbs_client": str(INPUTS / "kbs-client-cpu"),
            "cpu_model": "EPYC-v4",
        },
        "intel_tdx": {
            "enabled": True,
            "attester": "tdx",
            "firmware": str(INPUTS / "OVMF.inteltdx.fd"),
            "kbs_client": str(INPUTS / "kbs-client-cpu"),
            "cpu_model": "host",
            "quote_generation": {"type": "vsock", "cid": 2, "port": 4050},
        },
    },
}


CONTAINER_OPTIONS = {
    "user",
    "entrypoint",
    "command",
    "env",
    "volumes",
    "ports",
    "attestation_credentials",
    "tee_device",
    "capabilities",
    "pids_limit",
    "read_only_rootfs",
    "host_bin",
}


def contains_private_key(path):
    overlap = b""
    keep = max(map(len, PRIVATE_KEY_MARKERS)) - 1
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value = overlap + block
            if any(marker in value for marker in PRIVATE_KEY_MARKERS):
                return True
            overlap = value[-keep:]
    return False


def _elf_dependencies(path):
    """Read DT_NEEDED names without trusting incidental strings in the ELF."""
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:4] != b"\x7fELF":
        return set()
    elf_class, encoding = data[4:6]
    require(elf_class in (1, 2) and encoding in (1, 2), "Invalid kbs-client ELF format")
    endian = "<" if encoding == 1 else ">"
    header_format = "HHIIIIIHHHHHH" if elf_class == 1 else "HHIQQQIHHHHHH"
    program_format = "IIIIIIII" if elf_class == 1 else "IIQQQQQQ"
    dynamic_format = "iI" if elf_class == 1 else "qQ"
    try:
        header = struct.unpack_from(endian + header_format, data, 16)
    except struct.error:
        raise BuildError("Invalid kbs-client ELF header") from None
    program_offset, program_size, program_count = header[4], header[8], header[9]
    entry_size = struct.calcsize(endian + program_format)
    require(
        program_size >= entry_size and program_count < 4096,
        "Invalid kbs-client ELF program headers",
    )
    require(
        program_offset + program_size * program_count <= len(data),
        "Invalid kbs-client ELF program headers",
    )
    loads = []
    dynamic = None
    for index in range(program_count):
        entry = struct.unpack_from(endian + program_format, data, program_offset + index * program_size)
        entry_type = entry[0]
        offset, virtual_address, file_size = (
            (entry[1], entry[2], entry[4]) if elf_class == 1 else (entry[2], entry[3], entry[5])
        )
        require(offset + file_size <= len(data), "Invalid kbs-client ELF segment")
        if entry_type == 1:
            loads.append((virtual_address, offset, file_size))
        elif entry_type == 2:
            require(dynamic is None, "Invalid kbs-client ELF dynamic segments")
            dynamic = (offset, file_size)
    if dynamic is None:
        return set()

    dynamic_size = struct.calcsize(endian + dynamic_format)
    dynamic_offset, dynamic_length = dynamic
    require(dynamic_length % dynamic_size == 0, "Invalid kbs-client ELF dynamic table")
    needed = []
    string_address = string_size = None
    terminated = False
    for offset in range(dynamic_offset, dynamic_offset + dynamic_length, dynamic_size):
        tag, value = struct.unpack_from(endian + dynamic_format, data, offset)
        if tag == 0:
            terminated = True
            break
        if tag == 1:
            needed.append(value)
        elif tag == 5:
            string_address = value
        elif tag == 10:
            string_size = value
    require(terminated, "Invalid kbs-client ELF dynamic table")
    if not needed:
        return set()
    require(string_address is not None and string_size, "Invalid kbs-client ELF string table")
    candidates = [
        file_offset + string_address - virtual_address
        for virtual_address, file_offset, file_size in loads
        if virtual_address <= string_address and string_address + string_size <= virtual_address + file_size
    ]
    require(len(candidates) == 1, "Invalid kbs-client ELF string table")
    strings = data[candidates[0] : candidates[0] + string_size]
    dependencies = set()
    for offset in needed:
        require(offset < len(strings), "Invalid kbs-client ELF dependency")
        end = strings.find(b"\0", offset)
        require(end >= 0, "Invalid kbs-client ELF dependency")
        dependencies.add(strings[offset:end])
    return dependencies


def validate_kbs_client_linkage(path, gpu):
    """Reject a selector client whose NVAT linkage disagrees with its profile."""
    found = NVAT_SHARED_LIBRARY in _elf_dependencies(path)
    if gpu == "nvidia_cc":
        require(
            found,
            "GPU profile kbs-client must link libnvat.so.1; build it with the nvidia-attester feature",
        )
    else:
        require(
            not found,
            "CPU-only profile kbs-client must not link libnvat.so.1; build it without the nvidia-attester feature",
        )


class UniqueLoader(yaml.SafeLoader):
    pass


def mapping(loader, node, deep=False):
    result = {}
    for key, value in node.value:
        key = loader.construct_object(key, deep=deep)
        require_config(isinstance(key, str) and key not in result, "Duplicate or non-string YAML key")
        result[key] = loader.construct_object(value, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)


def load_yaml(path):
    path = Path(path).resolve()
    try:
        with path.open() as stream:
            value = yaml.load(stream, Loader=UniqueLoader)
    except yaml.YAMLError as error:
        # Parser exception strings include source lines, which may hold secrets.
        mark = getattr(error, "problem_mark", None)
        position = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        raise ConfigurationError("Invalid configuration YAML" + position) from None
    except OSError:
        raise ConfigurationError("Cannot read configuration file; check its path and permissions") from None
    require_config(isinstance(value, dict), "Configuration must be a mapping")
    return value


def local_path(config_path, value, directory=False):
    require_config(isinstance(value, str) and value, "Expected input path")
    path = Path(value)
    if not path.is_absolute():
        path = Path(config_path).resolve().parent / path
    path = path.resolve()
    require_config(path.is_dir() if directory else path.is_file(), "Input does not exist; check the configured path")
    return str(path)


def public_sidecar(path):
    """Reject private-key material before copying an unencrypted sidecar tree."""
    root = Path(path)
    for item in root.rglob("*"):
        require(not item.is_symlink(), "Clear-text sidecar inputs cannot contain symbolic links")
        if not item.is_file():
            continue
        name = item.name.lower()
        require(
            not name.endswith((".key", ".p12", ".pfx", ".jks"))
            and name not in ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"),
            "Private-key files must be placed in application_files (the encrypted vault)",
        )
        require(
            not contains_private_key(item),
            "Private-key material must be placed in application_files (the encrypted vault)",
        )
    return str(root)


def resolve_root_overlay_max_mib(profile):
    """Resolve the writable root capacity, defaulting to half of guest RAM."""
    memory_gib = profile.get("memory_gib")
    require(type(memory_gib) is int and memory_gib > 0, "Invalid memory_gib")
    value = profile.setdefault("root_overlay_max_mib", memory_gib * 512)
    require(
        type(value) is int and 0 < value <= memory_gib * 1024,
        "root_overlay_max_mib must be a positive integer no larger than guest RAM",
    )
    return value


def validate_gpu_policy(path):
    """Refuse a GPU policy that would accept a non-confidential or debug GPU.

    The AS applies these rules to its verified NRAS claims. Require the full
    safe rule set at Stage 1 so a profile cannot omit a required check. The
    policy generator checks the selected claims version separately.
    See config/gpu_policy.json for a conforming policy.
    """

    try:
        policy = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        raise BuildError("GPU policy is unreadable or not valid JSON") from None
    require(policy.get("version") == "3.0", "GPU policy must declare version 3.0")
    rules = policy.get("required-claims")
    require(isinstance(rules, dict), "GPU policy must state required-claims")

    def safe_subset(required, stated, prefix=""):
        require(isinstance(stated, dict), f"GPU policy does not constrain {prefix.rstrip('.')}")
        for claim, expected in required.items():
            name = prefix + claim
            require(claim in stated, f"GPU policy does not constrain {name}")
            if isinstance(expected, dict):
                safe_subset(expected, stated[claim], name + ".")
            else:
                require(
                    type(stated[claim]) is type(expected) and stated[claim] == expected,
                    f"GPU policy accepts an unsafe value for {name}",
                )

    safe_subset(GPU_REQUIRED_CLAIMS, rules)
    safe_subset(GPU_CLAIMS_IF_PRESENT, policy.get("claims-if-present"), "claims-if-present.")
    return path


def gpu_inputs(path, value):
    """Bind GPU repository trust roots and NVAT source provenance to Stage 1."""
    repositories = value.get("gpu_apt_repositories")
    require(isinstance(repositories, list) and repositories, "Supply authenticated gpu_apt_repositories")
    normalized = []
    for repository in repositories:
        require(isinstance(repository, dict) and "keyring" in repository, "GPU repository requires a keyring")
        metadata = {key: item for key, item in repository.items() if key != "keyring"}
        try:
            validate_apt_repositories([metadata])
        except ValueError as error:
            raise BuildError(str(error)) from None
        keyring = local_path(path, repository["keyring"])
        require(digest_file(keyring) == metadata["keyring_sha256"], "GPU repository keyring digest mismatch")
        normalized.append(dict(metadata, keyring=keyring))
    value["gpu_apt_repositories"] = normalized
    provenance = read_json(value["gpu_attestation_provenance"])
    require(isinstance(provenance, dict), "Invalid NVAT provenance")
    require(
        provenance.get("source_clean") is True
        and provenance.get("source_repository") == "https://github.com/NVIDIA/attestation-sdk.git"
        and provenance.get("source_commit") == NVAT_COMMIT,
        "NVAT provenance must match the selector client's pinned clean SDK source",
    )
    require(
        provenance.get("library_sha256") == digest_file(value["gpu_attestation_library"]),
        "NVAT library digest differs from its provenance",
    )
    require(provenance.get("build_environment") == "ubuntu-26.04-x86_64", "Build NVAT for the guest environment")


def nvidia_verifier_config(profile):
    """Translate a measured GPU endpoint into the selected Trustee verifier's settings."""
    version = nras_claims_version(profile)
    require(version in (REMOTE_CLAIMS_VERSION, NVREMOTE_CLAIMS_VERSION), "nras_claims_version must be '3.0' or '4.0'")
    endpoint = urlsplit(profile["gpu_attestation_url"])
    path = endpoint.path.rstrip("/")
    require(
        endpoint.scheme == "https"
        and endpoint.hostname
        and endpoint.username is None
        and not endpoint.query
        and not endpoint.fragment
        and path.endswith("/gpu"),
        "NVIDIA verifier URL must end in /gpu and use HTTPS without credentials, query, or fragment",
    )
    if version == NVREMOTE_CLAIMS_VERSION:
        require(profile.get("trustee_commit") == TRUSTEE_NVREMOTE_COMMIT, "NRAS claims 4.0 requires Trustee v0.23.0")
        suffix = "/v4/attest/gpu"
        require(path.endswith(suffix), "NvRemote GPU URL must end in /v4/attest/gpu")
        url = urlunsplit((endpoint.scheme, endpoint.netloc, path.removesuffix(suffix), "", ""))
        return {"type": "NvRemote", "nras_url": url}
    url = urlunsplit((endpoint.scheme, endpoint.netloc, path.removesuffix("/gpu"), "", ""))
    return {"type": "Remote", "verifier_url": url}


def validate_kbs_client_provenance(record, kbs_client, trustee_commit):
    """Bind the attester binary to upstream code plus the reviewed CLI patch.

    The record is produced by `cvmctl provenance` on the machine that built the
    client. A measured digest alone does not say which source produced it.
    """
    value = read_json(record)
    require(isinstance(value, dict), "Invalid kbs-client provenance")
    require(
        value.get("source_clean") is False,
        "kbs-client must expose the reviewed CoCo attestation-policy-selector API",
    )
    require(value.get("trustee_commit") == trustee_commit, "kbs-client provenance names another Trustee revision")
    require(
        value.get("guest_components_commit") == GUEST_COMPONENTS_SELECTOR_COMMIT,
        "kbs-client provenance names another guest-components revision",
    )
    require(
        value.get("kbs_client_patch_sha256") == digest_file(SOURCE / "cvm/build/kbs_client_policy_selector.patch"),
        "kbs-client provenance names another selector patch",
    )
    require(value.get("binary_sha256") == digest_file(kbs_client), "kbs-client digest differs from its provenance")
    return value


def profile(path):
    value = load_yaml(path)
    allowed = set(PROFILE_DEFAULTS) | {
        "acceptance_runner",
        "approval_signing_key",
        "gpu_policy",
        "gpu_packages",
        "gpu_attestation_url",
        "gpu_apt_repositories",
        "nras_claims_version",
        "root_overlay_max_mib",
    }
    unknown = set(value) - allowed
    # Stage 1 profiles are public build inputs. Secret-bearing fields would need
    # redacted diagnostics and must also be excluded from public build provenance.
    require(not unknown, "Unknown profile fields: " + ", ".join(sorted(map(str, unknown))))
    supplied_platforms = value.pop("platforms", None)
    defaults = copy.deepcopy(PROFILE_DEFAULTS)
    defaults.update(value)
    value = defaults
    if supplied_platforms is not None:
        require(isinstance(supplied_platforms, dict) and supplied_platforms, "No platforms configured")
        value["platforms"] = {}
        for name, settings in supplied_platforms.items():
            require(isinstance(settings, dict), "Platform settings must be a mapping")
            merged = copy.deepcopy(PROFILE_DEFAULTS["platforms"].get(name, {}))
            merged.update(settings)
            value["platforms"][name] = merged
    require(re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", value.get("profile_version", "")), "Invalid profile version")
    require(type(value.get("production_ready")) is bool, "production_ready must be boolean")
    require(value.get("gpu") in ("none", "nvidia_cc"), "gpu must be none or nvidia_cc")
    require(
        "nras_claims_version" not in value or value["gpu"] == "nvidia_cc", "nras_claims_version requires a GPU profile"
    )
    require(
        type(value.get("gpu_count")) is int and 1 <= value["gpu_count"] <= 8,
        "gpu_count must be an integer from 1 through 8",
    )
    require(type(value.get("snp_single_socket")) is bool, "snp_single_socket must be boolean")
    require(value.get("vault_header_bytes") == HEADER_BYTES, "Unsupported header range")
    require(value.get("vault_storage_profile") == STORAGE_PROFILE, "Unsupported authenticated storage profile")
    require(type(value.get("vault_prescan")) is bool, "vault_prescan must be boolean")
    try:
        validate_time_servers(value["time_servers"])
    except ValueError as error:
        raise BuildError(str(error)) from None
    require(value.get("guest_release") == "26.04", "This implementation targets an Ubuntu 26.04 guest")
    require(re.fullmatch(r"[a-f0-9]{40}", value.get("trustee_commit", "")), "Pin trustee_commit to a full revision")
    client_commit = value["trustee_commit"]
    if client_commit == TRUSTEE_NVREMOTE_COMMIT:
        # The reviewed selector client uses the same KBS protocol and treats the EAR as opaque.
        client_commit = TRUSTEE_COMMIT
    for key in ("attestation_policy_selector", "attestation_policy_id"):
        require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value.get(key, "")), f"Invalid {key}")
    require(
        value["attestation_policy_id"] != "default",
        "Bare-metal CVMs must not replace the default CoCo attestation policy",
    )
    try:
        kbs = urlparse(value.get("kbs_url", ""))
        kbs_port = kbs.port if kbs.port is not None else 443
    except (ValueError, TypeError):
        raise BuildError("KBS URL contains an invalid hostname or port") from None
    require(kbs.scheme == "https" and kbs.hostname, "KBS requires an HTTPS URL with a hostname")
    require(not kbs.username and not kbs.password, "KBS URL must not contain credentials")
    require(1 <= kbs_port <= 65535, "KBS URL contains an invalid port")
    require(value.get("token_algorithm") in ("RS256", "ES256", "EdDSA"), "Pin the AS token algorithm")
    require(isinstance(value.get("token_issuer"), str) and value["token_issuer"], "Pin the AS token issuer")
    # Reject unfilled documentation placeholders such as <exact-version>.
    for key in ("kernel_version", "python_version", "docker_version", "containerd_version", "cryptsetup_version"):
        require(isinstance(value.get(key), str) and value[key] and "<" not in value[key], f"Pin {key}")
    packages = value.get("required_system_packages")
    require(
        isinstance(packages, list) and packages and all(isinstance(p, str) and "=" in p for p in packages),
        "Every system package must have an exact apt version pin",
    )
    pins = dict(p.split("=", 1) for p in packages)
    require(len(pins) == len(packages) and all(pins.values()), "Duplicate or empty package pin")
    for package, field in (
        ("python3", "python_version"),
        ("docker.io", "docker_version"),
        ("containerd", "containerd_version"),
        ("cryptsetup-bin", "cryptsetup_version"),
    ):
        require(pins.get(package) == value[field], f"Package pin differs from {field}")
    require("chrony" in pins, "Pin chrony for the pre-attestation clock gate")
    require(
        "linux-image-" + value["kernel_version"] in pins and "linux-modules-" + value["kernel_version"] in pins,
        "Pin both the selected kernel image and its modules",
    )
    for key in ("vcpus", "memory_gib", "root_drive_size"):
        require(type(value.get(key)) is int and value[key] > 0, f"Invalid {key}")
    resolve_root_overlay_max_mib(value)
    ports(value.get("bootstrap_egress", []))
    require(kbs_port in value["bootstrap_egress"], "bootstrap_egress must include the kbs_url HTTPS port")
    require(isinstance(value.get("platforms"), dict) and value["platforms"], "No platforms configured")
    for name, settings in value["platforms"].items():
        require(name in PLATFORMS and isinstance(settings, dict), "Unsupported platform")
        require(settings.get("attester") == ("snp" if name == PLATFORMS[0] else "tdx"), "Attester mismatch")
        require(type(settings.get("enabled", True)) is bool, "enabled must be boolean")
        require(settings.get("cpu_model") and re.fullmatch(r"[A-Za-z0-9_.-]+", settings["cpu_model"]), "Pin CPU model")
    enabled_platforms = [p for p, v in value["platforms"].items() if v.get("enabled", True)]
    require(enabled_platforms, "At least one platform must be enabled")
    for name in enabled_platforms:
        settings = value["platforms"][name]
        for key in ("firmware", "kbs_client"):
            settings[key] = local_path(path, settings.get(key))
        validate_kbs_client_linkage(settings["kbs_client"], value["gpu"])
        if settings.get("kbs_client_provenance") is not None:
            settings["kbs_client_provenance"] = local_path(path, settings["kbs_client_provenance"])
            validate_kbs_client_provenance(settings["kbs_client_provenance"], settings["kbs_client"], client_commit)
        require(
            not str(settings["firmware"]).endswith(".ms.fd") or settings.get("shim"),
            "Secure Boot firmware requires a reviewed signed shim/kernel path; use inputs/OVMF.inteltdx.fd for measured direct boot",
        )
        if settings.get("shim"):
            require(name == "intel_tdx", "Shim direct boot currently requires the TDX/QEMU 10 profile")
            settings["shim"] = local_path(path, settings["shim"])
    for key in ("base_image", "build_firmware", "kbs_cert", "as_public_key", "attestation_policy", "reference_values"):
        value[key] = local_path(path, value.get(key))
    if value.get("approval_signing_key") is not None:
        value["approval_signing_key"] = local_path(path, value["approval_signing_key"])

    references = read_json(value["reference_values"])
    validate_references(references, enabled_platforms, gpu=value["gpu"] == "nvidia_cc")
    if "amd_sev_snp" in enabled_platforms:
        require(
            references.get("snp_single_socket") == value["snp_single_socket"],
            "Approved snp_single_socket reference must match the build profile",
        )
    if value["gpu"] == "nvidia_cc":
        for key in ("gpu_policy", "gpu_attestation_library", "gpu_attestation_provenance"):
            value[key] = local_path(path, value.get(key))
        gpu_inputs(path, value)
        validate_gpu_policy(value["gpu_policy"])
        require(urlparse(value.get("gpu_attestation_url", "")).scheme == "https", "GPU attestation requires HTTPS")
        version = nras_claims_version(value)
        require(
            version in (REMOTE_CLAIMS_VERSION, NVREMOTE_CLAIMS_VERSION), "nras_claims_version must be '3.0' or '4.0'"
        )
        if value["trustee_commit"] == TRUSTEE_NVREMOTE_COMMIT or version == NVREMOTE_CLAIMS_VERSION:
            nvidia_verifier_config(value)
        gpu_packages = value.get("gpu_packages")
        require(isinstance(gpu_packages, list) and gpu_packages, "Pin GPU driver/toolkit and NVAT packages")
        require(all(isinstance(p, str) and "=" in p for p in gpu_packages), "Pin every GPU package to an exact version")
        gpu_pins = dict(p.split("=", 1) for p in gpu_packages)
        require(len(gpu_pins) == len(gpu_packages) and all(gpu_pins.values()), "Duplicate or empty GPU package pin")
        require(not set(gpu_pins) & set(pins), "GPU package pins duplicate required_system_packages")
        for package in ("nvidia-container-toolkit",):
            require(package in gpu_pins, f"GPU profile must pin {package}")
        driver_meta = any(name.startswith("nvidia-driver-") for name in gpu_pins)
        precompiled_modules = any(name.startswith("linux-modules-nvidia-") for name in gpu_pins)
        require(
            driver_meta or (precompiled_modules and any(name.startswith("libnvidia-compute-") for name in gpu_pins)),
            "GPU profile must pin an NVIDIA driver or precompiled modules and compute library",
        )
    if value.get("acceptance_runner"):
        require(isinstance(value["acceptance_runner"], str), "acceptance_runner must be a command")
        if "/" in value["acceptance_runner"]:
            value["acceptance_runner"] = local_path(path, value["acceptance_runner"])
            require(os.access(value["acceptance_runner"], os.X_OK), "acceptance_runner must be executable")
    require(re.fullmatch(r"[a-z_][a-z0-9_-]*", value["build_user"]), "Invalid build user")
    return value


def cvm_image(config_path, value):
    """Resolve a profile-set folder or a pinned OCI registry reference."""
    require(isinstance(value, str) and value, "cvm_image must be a folder or registry digest reference")
    registry_url = value.startswith(("oci://", "https://"))
    reference = value.split("://", 1)[1] if registry_url else value
    if registry_url or "@sha256:" in reference:
        require(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*/[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}", reference),
            "cvm_image registry reference must be registry/repository@sha256:<64 lowercase hex characters>",
        )
        return reference
    require("://" not in value, "cvm_image supports HTTPS or oci registry URLs and local folders")
    return local_path(config_path, str(Path(value).expanduser()), directory=True)


def project(build_config, project_config=None):
    """Load shared builder settings; credentials are relative to this file.

    The project names the Trustee resource endpoint and the acceptance
    authorities whose signed approvals may select a production CVM bundle.
    """
    if project_config is not None:
        path = Path(project_config).expanduser().resolve()
        require_config(path.is_file(), "Project configuration does not exist; check --project-config")
    else:
        directory = Path(build_config).resolve().parent
        path = next(
            (
                parent / "cvm_project.yml"
                for parent in (directory, *directory.parents)
                if (parent / "cvm_project.yml").exists() or (parent / "cvm_project.yml").is_symlink()
            ),
            None,
        )
        require_config(path is not None, "No cvm_project.yml found; create it or pass --project-config")
        require_config(path.is_file(), "Project configuration is not a file; check cvm_project.yml")
    value = load_yaml(path)
    require_config(
        set(value) == {"trustee", "approval"}, "Project configuration must contain only trustee and approval"
    )
    service = value["trustee"]
    trustee_required = {"url", "ca", "admin_token_file"}
    require_config(
        isinstance(service, dict)
        and trustee_required <= set(service)
        and set(service) <= trustee_required | {"expiry_warning_seconds"},
        "Project trustee requires url, ca and admin_token_file; expiry_warning_seconds is optional",
    )
    warning_window = service.setdefault("expiry_warning_seconds", DEFAULT_EXPIRY_WARNING_SECONDS)
    require_config(
        type(warning_window) is int and warning_window >= 0,
        "Project trustee expiry_warning_seconds must be a nonnegative integer",
    )
    endpoint = service["url"]
    require_config(isinstance(endpoint, str) and endpoint, "Trustee requires an HTTPS URL")
    parsed = urlparse(endpoint)
    require_config(
        parsed.scheme == "https"
        and parsed.hostname
        and parsed.username is None
        and parsed.password is None
        and not parsed.query
        and not parsed.fragment
        and not any(char.isspace() for char in endpoint),
        "Trustee requires an HTTPS URL without credentials, query or fragment",
    )
    for key in ("ca", "admin_token_file"):
        service[key] = local_path(path, service[key])
    approval = value["approval"]
    require_config(
        isinstance(approval, dict) and set(approval) == {"public_keys"},
        "Project approval requires public_keys",
    )
    keys = approval["public_keys"]
    require_config(
        isinstance(keys, list) and keys and all(isinstance(key, str) and key for key in keys),
        "approval.public_keys must be a non-empty list of Ed25519 public key paths",
    )
    approval["public_keys"] = [local_path(path, key) for key in keys]
    load_public_keys(approval["public_keys"])
    return value


def application(path):
    value = load_yaml(path)
    require_config("trustee" not in value, "Move trustee from vault_build.yml to cvm_project.yml")
    allowed = {
        "cvm_image",
        "docker_archive",
        "image_id",
        "platforms",
        "application_files",
        "user_config",
        "user_data",
        "hosts_entries",
        "container",
        "applog_drive_size",
        "user_config_drive_size",
        "user_data_drive_size",
        "vault_drive_size",
        "allowed_ports",
        "allowed_out_ports",
        "allowed_in_cidrs",
        "allowed_out_cidrs",
        "requires_gpu",
        "max_token_age_seconds",
        "services",
        "nfs_mount",
    }
    require_config(
        not set(value) - allowed, "Unknown application input; provisioning schemas are external to the builder"
    )
    for key, default in {
        "applog_drive_size": 1,
        "user_config_drive_size": 1,
        "user_data_drive_size": 1,
        "vault_drive_size": 8,
    }.items():
        value.setdefault(key, default)
    require_config(
        re.fullmatch(r"sha256:[a-f0-9]{64}", value.get("image_id", "")), "image_id must be an immutable Docker image ID"
    )
    value["cvm_image"] = cvm_image(path, value.get("cvm_image"))
    value["docker_archive"] = local_path(path, value.get("docker_archive"))
    if "platforms" in value:
        platforms = value["platforms"]
        require_config(
            isinstance(platforms, list)
            and platforms
            and all(isinstance(platform, str) and platform in PLATFORMS for platform in platforms)
            and len(set(platforms)) == len(platforms),
            "platforms must be a non-empty list of distinct supported platforms, or omitted",
        )
    for key in ("application_files", "user_config", "user_data"):
        if key in value:
            value[key] = local_path(path, value[key], directory=True)
    for key in ("user_config", "user_data"):
        if key in value:
            public_sidecar(value[key])
    for key in ("applog_drive_size", "user_config_drive_size", "user_data_drive_size", "vault_drive_size"):
        require_config(type(value.get(key)) is int and value[key] > 0, f"{key} must be a positive integer GiB size")
    require_config(type(value.get("requires_gpu", False)) is bool, "requires_gpu must be boolean")
    value.setdefault("requires_gpu", False)
    if "max_token_age_seconds" in value:
        require_config(
            type(value["max_token_age_seconds"]) is int and 0 < value["max_token_age_seconds"] <= 300,
            "max_token_age_seconds must be an integer from 1 through 300",
        )
    for key in ("allowed_ports", "allowed_out_ports"):
        ports(value.setdefault(key, []))
    for key in ("allowed_in_cidrs", "allowed_out_cidrs"):
        if key in value:
            cidrs(value[key])
    container = value.setdefault("container", {})
    require_config(isinstance(container, dict), "container must be a mapping")
    require_config(not set(container) - CONTAINER_OPTIONS, "Unknown container option")
    for key in ("entrypoint", "command"):
        if key in container:
            require_config(
                isinstance(container[key], list)
                and all(isinstance(x, str) and "\x00" not in x for x in container[key]),
                f"container.{key} must be an argument array",
            )
    for key in ("attestation_credentials", "tee_device", "read_only_rootfs", "host_bin"):
        require_config(type(container.setdefault(key, key == "read_only_rootfs")) is bool, f"{key} must be boolean")
    require_config(
        "max_token_age_seconds" not in value or container["attestation_credentials"],
        "max_token_age_seconds requires container.attestation_credentials",
    )
    require_config(
        "max_token_age_seconds" not in value
        or value["max_token_age_seconds"] >= minimum_proof_lifetime(value["requires_gpu"]),
        "max_token_age_seconds must include the bounded proof renewal window and delivery margin",
    )
    if "user" in container:
        user = container["user"]
        require_config(
            isinstance(user, str)
            and re.fullmatch(r"[1-9][0-9]{0,9}(?::[1-9][0-9]{0,9})?", user)
            and all(int(part) < 4294967295 for part in user.split(":")),
            "container.user must be a non-root numeric UID or UID:GID",
        )
    capabilities(container.setdefault("capabilities", list(DEFAULT_CAPABILITIES)))
    pids_limit = container.setdefault("pids_limit", DEFAULT_PIDS_LIMIT)
    require_config(type(pids_limit) is int and 1 <= pids_limit <= 1048576, "pids_limit must be a positive integer")
    env = container.setdefault("env", {})
    require_config(
        isinstance(env, dict)
        and all(
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)
            and isinstance(v, str)
            and not any(c in v for c in ("\x00", "\n", "\r"))
            for k, v in env.items()
        ),
        "Invalid environment mapping",
    )
    require_config(isinstance(container.setdefault("volumes", []), list), "container.volumes must be a list")
    require_config(isinstance(container.setdefault("ports", []), list), "container.ports must be a list")
    for volume in container["volumes"]:
        require_config(
            isinstance(volume, dict) and set(volume) == {"source", "target", "read_only"}, "Invalid volume mapping"
        )
        require_config(type(volume["read_only"]) is bool, "read_only must be boolean")
        source, target = PurePosixPath(volume["source"]), PurePosixPath(volume["target"])
        require_config(
            source.is_absolute()
            and target.is_absolute()
            and ".." not in source.parts + target.parts
            and "," not in str(source) + str(target),
            "Volume paths must be absolute without traversal",
        )
        require_config(
            source.parts[1:2] in (("vault",), ("applog",), ("user_config",), ("user_data",)),
            "Unsupported volume source",
        )
        require_config(
            source.parts[1] not in ("user_config", "user_data") or volume["read_only"],
            "Sidecar inputs must remain read-only",
        )
        if source.parts[1] == "vault":
            require_config(source.is_relative_to("/vault/application"), "Container cannot mount vault control files")
            require_config(
                volume["read_only"]
                or any(source.is_relative_to(p) for p in ("/vault/application/runtime", "/vault/application/data")),
                "Only application runtime/data may be writable",
            )
        require_config(
            str(target) not in ("/", "/vault", "/applog", "/user_config", "/user_data", "/host/bin", "/host/lib"),
            "Cannot replace mandatory mounts",
        )
    for port in container["ports"]:
        require_config(
            isinstance(port, dict) and set(port) == {"host", "container"}, "Port mappings need host/container"
        )
        ports([port["host"]])
        ports([port["container"]])
        require_config(port["host"] in value["allowed_ports"], "Container port is not allowed by firewall")
    hosts = value.setdefault("hosts_entries", {})
    require_config(isinstance(hosts, dict), "hosts_entries must be a mapping")
    for hostname, address in hosts.items():
        require_config(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", hostname), "Invalid hostname")
        try:
            ipaddress.ip_address(address)
        except ValueError:
            require_config(False, "hosts_entries requires literal IP addresses")
    text = canonical(container).decode()
    require_config(
        not any(
            item in text for item in ("/dev/sev", "/dev/tdx", "snpguest", "cpu_attestation_snp", "cpu_attestation_tdx")
        ),
        "Launch configuration must obtain TEE settings from the generic runtime",
    )

    require_config(isinstance(value.setdefault("services", []), list), "services must be a list of unit file paths")
    value["services"] = [local_path(path, item) for item in value["services"]]
    for item in value["services"]:
        validate_service(Path(item).name, Path(item).read_text())
    if value.get("nfs_mount") is not None:
        validate_nfs_mount(value["nfs_mount"])
    return value
