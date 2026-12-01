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
from nvflare.apis.job_def import DEFAULT_STUDY
from nvflare.cli_unknown_cmd_exception import CLIUnknownCmdException
from nvflare.fuel.common.excepts import AdminCertAcquisitionError
from nvflare.tool.auth_status import inspect_auth_status
from nvflare.tool.cli_output import is_json_mode, output_error, output_error_message, output_ok, print_human
from nvflare.tool.cli_schema import handle_schema_flag
from nvflare.tool.cli_session import add_startup_kit_selection_args
from nvflare.tool.kit.kit_config import StartupKitConfigError

CMD_AUTH = "auth"
_status_parser = None


def def_auth_cli_parser(sub_cmd):
    global _status_parser
    parser = sub_cmd.add_parser(CMD_AUTH, help="inspect administrator credentials")
    commands = parser.add_subparsers(dest="auth_sub_cmd", metavar="", required=True)
    _status_parser = commands.add_parser(
        "status",
        help="show local administrator credential and cache status",
        description="Inspect local administrator credentials without signing in or renewing.",
    )
    add_startup_kit_selection_args(_status_parser)
    _status_parser.add_argument(
        "--study", default=DEFAULT_STUDY, help="study to show alongside certificate entitlements"
    )
    _status_parser.add_argument("--schema", action="store_true", help="print command schema as JSON and exit")
    return {CMD_AUTH: parser}


def handle_auth_cli_cmd(args):
    if args.auth_sub_cmd != "status":
        raise CLIUnknownCmdException("expected 'nvflare auth status'")
    handle_schema_flag(
        _status_parser,
        "nvflare auth status",
        ["nvflare auth status --kit-id example --study research"],
        getattr(args, "_argv", []),
        mutating=False,
        idempotent=True,
        output_modes=["txt", "json"],
    )
    try:
        status = inspect_auth_status(args)
    except StartupKitConfigError as e:
        output_error("STARTUP_KIT_MISSING", exit_code=4, detail=str(e), hint=e.hint)
        return

    if is_json_mode():
        output_ok(status)
    else:
        _print_auth_status(status)


def _print_auth_status(status):
    for section, fields in status.items():
        print_human(section.replace("_", " ").capitalize())
        for field, value in fields.items():
            label = field.replace("_", " ").capitalize()
            if isinstance(value, dict):
                issue = value.get("detail") or value["code"]
                print_human(f"  {label:<24} {issue}")
                print_human(f"  {'Hint':<24} {value['hint']}")
                continue
            if value is None:
                value = "Unavailable"
            elif isinstance(value, list):
                value = ", ".join(value) or "None"
            if isinstance(value, str):
                value = "".join(char if char.isprintable() else " " for char in value)
            print_human(f"  {label:<24} {value}")


# Provider exception text may contain subprocess arguments or custom provider output.
# Expose only categories and guidance defined by NVFlare.
_ACQUISITION_ERRORS = {
    "invalid_identity": (
        "AUTH_ADMIN_IDENTITY_REJECTED",
        "The issuer returned a certificate with an invalid administrator identity.",
        "Check the certificate template for the administrator identity, organization, and role.",
    ),
    "invalid_san": (
        "AUTH_ADMIN_INVALID_SAN",
        "The issuer returned a certificate with invalid study URI SANs.",
        "Check the CA template for malformed, duplicate, or excessive study URI SANs.",
    ),
    "key_mismatch": (
        "AUTH_ADMIN_KEY_MISMATCH",
        "The administrator certificate and private key do not match.",
        "Check that the provider returns the certificate and key from the same issuance.",
    ),
    "invalid_chain": (
        "AUTH_ADMIN_INVALID_CHAIN",
        "The administrator certificate could not be validated against the project CA.",
        "Check certificate validity and the issuer chain against the kit's project CA.",
    ),
}
_ISSUANCE_ERROR = (
    "AUTH_ADMIN_ISSUANCE_FAILED",
    "Could not obtain a usable administrator certificate.",
    "Check the certificate provider configuration, CA reachability, and IdP sign-in and study grants.",
)


def output_acquisition_error(error: AdminCertAcquisitionError) -> None:
    reason = error.reason if isinstance(error.reason, str) else ""
    code, message, hint = _ACQUISITION_ERRORS.get(reason, _ISSUANCE_ERROR)
    output_error_message("AUTH_FAILED", message, hint, exit_code=2, data={"auth_code": code})
