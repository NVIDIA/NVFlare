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

"""Run an isolated, deny-by-default lab upstream Trustee.

Requires an unmodified, supported Trustee server and lab state created by
prepare_lab.py with either disposable or explicitly staged identity material.
Never contacts another KBS deployment.
"""

import os
import signal
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cvm.build import config as build_config
from cvm.build.config import SOURCE
from cvm.build.cvm import contract
from cvm.common.errors import BuildError, require
from cvm.common.gpu_policy import render as render_gpu_policy
from cvm.common.io import canonical, digest_file, read_json, write_json
from cvm.common.references import reference_record_name, render_reference_policy
from cvm.common.versions import TRUSTEE_NVREMOTE_COMMIT
from cvm.trustee.client import encode
from cvm.trustee.provenance import provenance


def verifier_config(profiles, snp_vcek_store=None):
    """Return the lab verifier configuration required by the selected profiles."""
    result = read_json(SOURCE / "trustee/kbs.json")["attestation_service"]["verifier_config"]
    gpu_configs = [
        build_config.nvidia_verifier_config(profile) for profile in profiles if profile["gpu"] == "nvidia_cc"
    ]
    if gpu_configs:
        require(
            all(config == gpu_configs[0] for config in gpu_configs[1:]),
            "Lab GPU profiles must use the same NVIDIA verifier URL and mode",
        )
        result["nvidia_verifier"] = gpu_configs[0]
    if any(
        "amd_sev_snp" in profile.get("platforms", {}) and profile["platforms"]["amd_sev_snp"].get("enabled", True)
        for profile in profiles
    ):
        store = snp_vcek_store or "/opt/confidential-containers/attestation-service/kds-store"
        require(isinstance(store, str) and Path(store).is_absolute(), "Lab SNP VCEK store must be an absolute path")
        require((Path(store) / "vcek").is_dir(), "Populate the lab SNP VCEK store before starting Trustee")
        result["snp_verifier"] = {"vcek_sources": [{"type": "OfflineStore", "path": store}, {"type": "KDS"}]}
    return result


def endpoint_settings(lab_state, environ=None):
    """Return the local listener and identity-preserving administration URL."""
    environ = os.environ if environ is None else environ
    public_url = lab_state["kbs_url"].rstrip("/")
    endpoint = urllib.parse.urlsplit(public_url)
    require(
        endpoint.scheme == "https"
        and endpoint.hostname
        and endpoint.path in ("", "/")
        and not endpoint.query
        and not endpoint.fragment,
        "Lab state contains an invalid KBS URL",
    )
    try:
        endpoint_port = endpoint.port or 443
        listen_port = int(environ.get("CVM_LAB_KBS_PORT", endpoint_port))
    except (TypeError, ValueError):
        raise BuildError("Lab KBS port must be an integer") from None
    require(listen_port == endpoint_port, "CVM_LAB_KBS_PORT must match the measured KBS URL port")
    listen_host = environ.get("CVM_LAB_KBS_HOST", "127.0.0.1")
    require(
        isinstance(listen_host, str) and listen_host and not any(c.isspace() for c in listen_host),
        "Invalid lab KBS listener host",
    )
    administration_url = public_url if lab_state.get("identity") == "provided" else f"https://127.0.0.1:{endpoint_port}"
    return listen_host, listen_port, administration_url


def main(directory):
    directory = Path(directory).resolve()
    lab_state = read_json(directory / "lab-state.json")
    source = directory / "trustee-source"
    trustee_build = provenance(source, source / "target/release/kbs")
    require(trustee_build["source_clean"] is True, "The lab requires an unmodified Trustee server")
    nvremote = trustee_build["trustee_commit"] == TRUSTEE_NVREMOTE_COMMIT
    pki = Path(lab_state["pki"])
    kbs_host, kbs_port, administration_url = endpoint_settings(lab_state)
    state = directory / "lab-kbs"
    state.mkdir(mode=0o700, exist_ok=True)
    storage = state / "storage"
    policies = storage / "attestation_service_policy"
    policies.mkdir(parents=True, exist_ok=True)
    strict = (directory / "config/attestation_policy.rego").read_text()
    default_reference = "cvm_profile_lab_default_deny"
    (policies / "default_cpu.rego").write_text(render_reference_policy(strict, default_reference))
    (policies / "default_gpu.rego").write_text(
        render_gpu_policy(read_json(directory / "config/gpu_policy.json"), default_reference, nvremote=nvremote)
    )
    for device in ("switch", "ppcie"):
        (policies / ("default_" + device + ".rego")).write_text(
            'package policy\nimport rego.v1\ntrust_claims := {"hardware": 97}\n'
        )
    (storage / "reference_value").mkdir(exist_ok=True)
    resource_policy = storage / "kbs/resource-policy.rego"
    resource_policy.parent.mkdir(exist_ok=True)
    if not resource_policy.exists():
        resource_policy.write_text("package policy\nimport rego.v1\ndefault allow := false\n")
    as_chain = state / "as-chain.pem"
    as_chain.write_bytes((pki / "as.pem").read_bytes() + (directory / "inputs/test-as-ca.pem").read_bytes())
    (storage / "repository").mkdir(mode=0o700, exist_ok=True)
    policy_id_map = {}
    immutable_as_policies = {}
    profiles = []
    profile_paths = lab_state.get("profiles")
    if profile_paths is None:
        profile_paths = [lab_state["profile"]] if "profile" in lab_state else []
    require(isinstance(profile_paths, list), "Lab profiles must be a list")
    policy_ids = set()
    for profile_path in profile_paths:
        profile = build_config.profile(profile_path)
        require(
            profile["trustee_commit"] == trustee_build["trustee_commit"],
            "Lab profile does not match the Trustee server revision",
        )
        profiles.append(profile)
        profile_contract = contract(profile)
        reference_id = reference_record_name(profile["profile_version"], profile_contract)
        selector = profile["attestation_policy_selector"]
        policy_id = profile["attestation_policy_id"]
        require(selector not in policy_id_map, "Duplicate lab attestation policy selector")
        require(policy_id not in policy_ids, "Duplicate lab attestation policy ID")
        policy_id_map[selector] = [policy_id]
        policy_ids.add(policy_id)
        cpu_policy = policies / (policy_id + "_cpu.rego")
        cpu_policy.write_text(render_reference_policy(Path(profile["attestation_policy"]).read_text(), reference_id))
        immutable_as_policies[policy_id + "_cpu"] = digest_file(cpu_policy)
        if profile["gpu"] == "nvidia_cc":
            gpu_policy = policies / (policy_id + "_gpu.rego")
            gpu_policy.write_text(render_gpu_policy(read_json(profile["gpu_policy"]), reference_id, nvremote=nvremote))
            immutable_as_policies[policy_id + "_gpu"] = digest_file(gpu_policy)

    config = {
        "http_server": {
            "sockets": [f"{kbs_host}:{kbs_port}"],
            "insecure_http": False,
            "private_key": str(pki / "server.key"),
            "certificate": str(pki / "server.pem"),
        },
        "attestation_token": {
            "insecure_header_jwk": False,
            "trusted_certs_paths": [str(directory / "inputs/test-as-ca.pem")],
        },
        "admin": {
            "authorization_mode": "AuthenticatedAuthorization",
            "authentication": {
                "bearer_jwt": {
                    "identity_providers": [
                        {
                            "issuer": "cvm-builder",
                            "audience": "coco-trustee",
                            "public_key_uri": str(pki / "kbs-admin.pub"),
                        }
                    ]
                }
            },
            "authorization": {
                "regex_acl": {
                    "acls": [
                        {
                            "role": "cvm-policy",
                            "allowed_endpoints": "^/kbs/v0/(resource-policy|reference-value/[^/]+)$",
                        },
                        {
                            "role": "cvm-resources",
                            "allowed_endpoints": "^/kbs/v0/resource/keys/[^/]+/[^/]+$",
                        },
                    ]
                }
            },
        },
        "storage_backend": {
            "storage_type": "local_fs",
            "backends": {"local_fs": {"dir_path": str(storage)}},
        },
        "session_storage_type": "memory",
        "attestation_service": {
            "type": "coco_as_builtin",
            "policy_id_map": policy_id_map,
            "verifier_config": verifier_config(profiles, lab_state.get("snp_vcek_store")),
            "attestation_token_broker": {
                "duration_min": 5,
                "issuer_name": "CoCo-Attestation-Service",
                "signer": {"key_path": str(pki / "as.key"), "cert_path": str(as_chain)},
            },
        },
        "plugins": [{"name": "resource", "storage_backend_type": "kvstorage"}],
    }
    write_json(state / "kbs.json", config)
    # Only the lab issuer has the signing key; builders get a fixed-role token.
    key = serialization.load_pem_private_key((pki / "kbs-admin.key").read_bytes(), None)
    now = int(time.time())
    claims = {
        "iat": now,
        "nbf": now - 5,
        "exp": now + 3600,
        "role": "cvm-resources",
        "iss": "cvm-builder",
        "aud": "coco-trustee",
    }
    body = encode(canonical({"alg": "EdDSA", "typ": "JWT"})) + "." + encode(canonical(claims))
    token_path = pki / "resource-token.jwt"
    token_path.write_text(body + "." + encode(key.sign(body.encode())))
    token_path.chmod(0o600)
    write_json(
        state / "resources.json",
        {
            "url": administration_url,
            "ca": str(directory / "inputs/test-ca.pem"),
            "admin_token_file": str(token_path),
        },
    )
    config_admin = {
        "url": administration_url,
        "ca": str(directory / "inputs/test-ca.pem"),
        "admin_private_key": str(pki / "kbs-admin.key"),
        "storage_directory": str(storage),
        "resource_policy_file": str(resource_policy),
        # Upstream Trustee treats every file below storage/kbs as a policy.
        # Keep the publisher lock outside that directory so the lock file is
        # never parsed as a Rego policy.
        "policy_lock": str(state / "resource-policy.lock"),
        "state": str(state / "admin"),
        "deployment_receipt": str(state / "deployment-receipt.json"),
        "trustee_binary": str(directory / "trustee-source/target/release/kbs"),
        "trustee_build": str(state / "trustee_build.json"),
    }
    write_json(state / "admin.json", config_admin)
    write_json(state / "trustee_build.json", trustee_build)
    write_json(
        state / "deployment-receipt.json",
        {
            "trustee_commit": trustee_build["trustee_commit"],
            "source_clean": True,
            # Starting a service is not evidence that its authorization works.
            # Qualify it with the live HTTP suite, then generate a receipt with
            # cvmctl admin deployment-receipt before installing any candidate.
            "policy_selection_tested": False,
            "unauthorized_administration_denied": False,
            "policy_id_map": policy_id_map,
            "immutable_as_policies": immutable_as_policies,
        },
    )
    processes = []
    stopping = False

    def terminate(signum, frame):
        nonlocal stopping
        stopping = True

    previous = {number: signal.signal(number, terminate) for number in (signal.SIGTERM, signal.SIGHUP)}
    try:
        log = (state / "kbs.log").open("ab")
        processes.append(
            subprocess.Popen(
                [
                    "sudo",
                    "-n",
                    "env",
                    "RUST_LOG=warn",
                    str(directory / "trustee-source/target/release/kbs"),
                    "--config-file",
                    str(state / "kbs.json"),
                ],
                stdout=log,
                stderr=log,
                env=dict(os.environ, RUST_LOG="warn"),
            )
        )
        write_json(state / "pids.json", {"kbs": processes[0].pid})
        print("Isolated upstream Trustee started", flush=True)
        while not stopping and all(process.poll() is None for process in processes):
            time.sleep(1)
        if stopping:
            return
        raise RuntimeError("Lab service exited; inspect its protected log")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for number, handler in previous.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    main(sys.argv[1])
