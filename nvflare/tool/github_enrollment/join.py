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

"""Enroll a GitHub account and assemble a FLARE startup kit locally."""

import base64
import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding

from nvflare.apis.utils.format_check import name_check
from nvflare.fuel.sec.admin_cert import is_enrolled_credential
from nvflare.fuel.sec.admin_cert_provider import validate_admin_cert_files
from nvflare.tool.cert.file_utils import safe_project_name_error
from nvflare.tool.cert.fingerprint import cert_fingerprint_sha256
from nvflare.tool.cli_output import output_error_message, output_ok, print_human
from nvflare.tool.cli_schema import handle_schema_flag
from nvflare.tool.github_enrollment import github, signer


def def_join_parser(sub_cmd) -> dict:
    global _parser
    _parser = sub_cmd.add_parser(
        "join",
        help="Experimental: join a FLARE project with your GitHub account",
        description="Post a public certificate request to the enrollment repository and build your FLARE startup kit locally.",
    )
    _parser.add_argument("repository", help="github://OWNER/REPO from the project admin")
    _parser.add_argument("-w", "--workspace", default="workspace", help="Local startup kit workspace")
    _parser.add_argument("--timeout", type=int, default=300, help="Seconds to wait for GitHub Actions")
    _parser.add_argument("--schema", action="store_true", help="Show the command schema")
    return {"join": _parser}


def _certificate(repo, issue):
    name = f"nvflare-{issue}"
    for artifact in github.api(f"{repo}/actions/artifacts?name={name}")["artifacts"]:
        if artifact["name"] != name or artifact["expired"]:
            continue
        if artifact["size_in_bytes"] > 65536:
            raise ValueError("Unexpected enrollment artifact size")
        archive = github.gh("api", f"{repo}/actions/artifacts/{int(artifact['id'])}/zip")
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            if bundle.namelist() != ["client.crt"] or bundle.getinfo("client.crt").file_size > 16384:
                raise ValueError("Expected a single public certificate")
            return bundle.read("client.crt")


def _rejection(repo, issue):
    runs = github.api(f"{repo}/actions/workflows/{github.WORKFLOW}/runs?event=issues&per_page=100")
    for run in runs["workflow_runs"]:
        if (
            run["display_title"] == f"{signer.TITLE} #{issue}"
            and run["status"] == "completed"
            and run["conclusion"] != "success"
        ):
            return run["html_url"]


def _wait_for_certificate(repo, issue, timeout):
    deadline = time.monotonic() + timeout
    while True:
        cert = _certificate(repo, issue)
        if cert:
            return cert
        rejection = _rejection(repo, issue)
        if rejection:
            raise RuntimeError(f"Issue #{issue} was rejected. Send {rejection} to the project admin.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"No certificate for issue #{issue}. Check the enrollment workflow with the project admin."
            )
        time.sleep(min(5, remaining))


def join(args):
    from nvflare.tool.cert.cert_commands import generate_csr_files
    from nvflare.tool.package.package_commands import _build_selected_participant_package

    repository, repo = github.parse_repository(args.repository)
    profile = json.loads(github.read_file(repo, signer.PROFILE))
    protocol = profile.get("protocol")
    if protocol != signer.PROTOCOL:
        raise ValueError(
            f"The project uses enrollment protocol {protocol} and this NVFlare supports {signer.PROTOCOL}. "
            "Install the NVFlare version the project admin shared."
        )
    login = github.api("user")["login"]
    name = signer.participant_name(login, github.read_file(repo, signer.ROSTER))
    project, host = profile["project"], profile["host"]
    if (
        safe_project_name_error(project)
        or name_check(host, "server")[0]
        or profile["scheme"] not in ("http", "grpc", "tcp")
    ):
        raise ValueError("Invalid FLARE project profile")
    for port in (profile["port"], profile["admin_port"]):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid FLARE project port")
    if (Path(args.workspace) / project / "prod_00" / name).exists():
        raise ValueError("Startup kit already exists. Choose a different workspace with -w to enroll again.")

    with tempfile.TemporaryDirectory(prefix="nvflare-join-") as folder:
        root = Path(folder) / "rootCA.pem"
        root.write_text(profile["root_ca"], encoding="ascii")
        ca = x509.load_pem_x509_certificate(root.read_bytes())
        request = generate_csr_files(name, signer.ORG, signer.ROLE, folder)
        if not request:
            return
        csr = x509.load_pem_x509_csr(Path(request["csr_path"]).read_bytes())
        body = base64.b64encode(csr.public_bytes(Encoding.DER)).decode("ascii")
        issue = github.api(f"{repo}/issues", "POST", {"title": signer.TITLE, "body": body})
        number = int(issue["number"])
        print_human(f"Waiting for https://github.com/{repository}/issues/{number} as {name}")
        cert = Path(folder) / "client.crt"
        cert.write_bytes(_wait_for_certificate(repo, number, args.timeout))
        leaf = validate_admin_cert_files(str(cert), request["key_path"], str(root))
        if leaf.subject != signer.subject(name) or not is_enrolled_credential(leaf):
            raise ValueError("Issued certificate does not match your enrolled identity")
        return _build_selected_participant_package(
            args=args,
            project_name=project,
            name=name,
            org=signer.ORG,
            kit_type=signer.ROLE,
            scheme=profile["scheme"],
            host=host,
            port=profile["port"],
            admin_port=profile["admin_port"],
            cert_path=str(cert),
            key_path=request["key_path"],
            rootca_path=str(root),
            provision_version="00",
            rootca_fingerprint=cert_fingerprint_sha256(ca),
        )


def handle_join(args):
    handle_schema_flag(_parser, "nvflare join", ["nvflare join github://org/project"], sys.argv[1:], mutating=True)
    try:
        result = join(args)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        output_error_message(
            "ENROLLMENT_FAILED",
            f"GitHub enrollment failed: {exc}",
            "Check the repository URL, gh login and roster.",
            exit_code=1,
        )
    if not isinstance(result, dict):
        raise SystemExit(1)
    output_ok(result)
