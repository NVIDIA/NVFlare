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

"""Let GitHub users join a provisioned FLARE project."""

import base64
import json
import os
import sys
from pathlib import Path

from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID

from nvflare.lighter.constants import ConnSecurity, ProvFileName
from nvflare.lighter.impl.cert import _CertState
from nvflare.lighter.provision import prepare_project
from nvflare.lighter.utils import (
    Identity,
    generate_cert,
    generate_keys,
    load_crt_bytes,
    load_private_key,
    load_yaml,
    serialize_cert,
    serialize_pri_key,
)
from nvflare.tool.cert.file_utils import safe_project_name_error
from nvflare.tool.cli_output import output_error_message, output_ok
from nvflare.tool.cli_schema import handle_schema_flag
from nvflare.tool.github_enrollment import github, signer

_SECRET = "NVFLARE_ENROLLMENT_KEY"


def def_invite_parser(sub_cmd) -> dict:
    global _parser
    _parser = sub_cmd.add_parser(
        "invite",
        help="Experimental: let GitHub users join a provisioned FLARE project",
        description="Install the enrollment workflow, project profile and signing key on a GitHub repository.",
    )
    _parser.add_argument("repository", help="github://OWNER/REPO of the enrollment repository")
    _parser.add_argument("-p", "--project_file", default="project.yml", help="Project file used by nvflare provision")
    _parser.add_argument("-w", "--workspace", default="workspace", help="Workspace used by nvflare provision")
    _parser.add_argument("--schema", action="store_true", help="Show the command schema")
    return {"invite": _parser}


def _enrollment_ca(root, root_key):
    """A root-issued CA for the external signer; FLARE accepts only enrolled lead users from it."""
    key, public_key = generate_keys()
    cert = generate_cert(
        subject=Identity(signer.CA_NAME),
        issuer=root.subject,
        signing_pri_key=root_key,
        subject_pub_key=public_key,
        ca=True,
        ca_path_length=0,
        not_valid_after=root.not_valid_after_utc,
        extra_extensions=[(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), False)],
    )
    return cert, key


def _project_profile(project, workspace):
    project_dir = Path(workspace) / project.name
    state = _CertState(str(project_dir / "state"))
    kits = sorted(project_dir.glob("prod_[0-9][0-9]"))
    if not state.get_root_cert() or not state.get_root_pri_key() or not kits:
        raise ValueError("Run nvflare provision for this project first")
    if safe_project_name_error(project.name):
        raise ValueError("Use a simple project name without spaces")
    if any((participant.org or "").lower() == signer.ORG for participant in project.get_all_participants()):
        raise ValueError(f"The {signer.ORG} organization is reserved for enrolled users")
    server = project.get_server()
    config = kits[-1] / server.name / "startup" / ProvFileName.FED_SERVER_JSON
    generated = json.loads(config.read_bytes())["servers"][0]
    host, _, port = generated["service"]["target"].rpartition(":")
    if (
        generated["connection_security"] != ConnSecurity.MTLS
        or host != server.name
        or generated["admin_server"] != server.name
    ):
        raise ValueError("Enrollment requires a directly reachable mTLS server using its provisioned hostname")
    root = load_crt_bytes(state.get_root_cert().encode("ascii"))
    enrollment_ca, key = _enrollment_ca(root, load_private_key(state.get_root_pri_key()))
    profile = {
        "protocol": signer.PROTOCOL,
        "project": project.name,
        "host": host,
        "scheme": generated["service"]["scheme"],
        "port": int(port),
        "admin_port": generated["admin_port"],
        "root_ca": serialize_cert(root).decode("ascii"),
        "enrollment_ca": serialize_cert(enrollment_ca).decode("ascii"),
    }
    return profile, key


def _commit(repo, profile):
    info = github.api(repo)
    profile["repository_id"] = info["id"]
    branch = info["default_branch"]
    head = github.api(f"{repo}/branches/{branch}")["commit"]
    tree = head["commit"]["tree"]["sha"]
    source = Path(signer.__file__)
    files = {
        "enroll.py": source.read_text(encoding="utf-8"),
        f".github/workflows/{github.WORKFLOW}": source.with_name("enroll.yml").read_text(encoding="utf-8"),
        signer.PROFILE: json.dumps(profile, indent=2) + "\n",
    }
    # Project admins manage the roster on GitHub, so an existing one stays as it is.
    if all(entry["path"] != signer.ROSTER for entry in github.api(f"{repo}/git/trees/{tree}")["tree"]):
        files[signer.ROSTER] = "[]\n"
    entries = [{"path": path, "mode": "100644", "type": "blob", "content": body} for path, body in files.items()]
    new_tree = github.api(f"{repo}/git/trees", "POST", {"base_tree": tree, "tree": entries})
    commit = github.api(
        f"{repo}/git/commits",
        "POST",
        {"message": "Set up NVFlare enrollment", "tree": new_tree["sha"], "parents": [head["sha"]]},
    )
    github.api(f"{repo}/git/refs/heads/{branch}", "PATCH", {"sha": commit["sha"]})


def invite(args):
    repository, repo = github.parse_repository(args.repository)
    project = prepare_project(load_yaml(os.path.abspath(args.project_file)))
    profile, key = _project_profile(project, args.workspace)
    _commit(repo, profile)
    github.gh(
        "secret",
        "set",
        _SECRET,
        "--repo",
        f"github.com/{repository}",
        data=base64.b64encode(serialize_pri_key(key)),
    )
    return {
        "repository": f"https://github.com/{repository}",
        "roster": f"https://github.com/{repository}/blob/HEAD/{signer.ROSTER}",
        "join_command": f"nvflare join github://{repository}",
    }


def handle_invite(args):
    handle_schema_flag(
        _parser,
        "nvflare invite",
        ["nvflare invite github://org/project -p project.yml"],
        sys.argv[1:],
        mutating=True,
    )
    try:
        result = invite(args)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        output_error_message(
            "ENROLLMENT_SETUP_FAILED",
            f"GitHub enrollment setup failed: {exc}",
            "Correct the problem and run the command again. Startup kits are unchanged.",
            exit_code=1,
        )
    output_ok(result)
