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
import os
import sys
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone

from nvflare.apis.job_def import DEFAULT_STUDY
from nvflare.apis.utils.format_check import name_check
from nvflare.cli_unknown_cmd_exception import CLIUnknownCmdException
from nvflare.fuel.common.excepts import AdminCertAcquisitionError
from nvflare.tool.auth_status import AuthCacheClearError, clear_auth_cache, inspect_auth_status
from nvflare.tool.cli_output import (
    get_validated_connect_timeout,
    is_json_mode,
    output_error,
    output_error_message,
    output_ok,
    print_human,
)
from nvflare.tool.cli_schema import handle_schema_flag
from nvflare.tool.cli_session import (
    add_startup_kit_selection_args,
    new_cli_session,
    resolve_admin_user_and_dir_for_args,
)
from nvflare.tool.kit.kit_config import StartupKitConfigError

CMD_AUTH = "auth"
_auth_parsers = {}


def _study_name(value):
    if name_check(value, "study")[0]:
        raise argparse.ArgumentTypeError(
            "use 1 to 63 lowercase letters, digits, underscores, or hyphens, starting and ending with a letter or digit"
        )
    return value


def def_auth_cli_parser(sub_cmd):
    parser = sub_cmd.add_parser(CMD_AUTH, help="sign in and manage local administrator credentials")
    commands = parser.add_subparsers(dest="auth_sub_cmd", metavar="", required=True)
    descriptions = {
        "login": "Sign in to verify server access and obtain a certificate if needed.",
        "status": "Inspect local administrator credentials and cache status.",
        "logout": "Clear cached provider credentials for the selected kit.",
    }
    for name, description in descriptions.items():
        command = commands.add_parser(name, help=description, description=description)
        add_startup_kit_selection_args(command)
        if name != "logout":
            study_help = (
                "study to sign in to" if name == "login" else "study to show alongside certificate entitlements"
            )
            command.add_argument("--study", type=_study_name, default=DEFAULT_STUDY, help=study_help)
        command.add_argument("--schema", action="store_true", help="print command schema as JSON and exit")
        _auth_parsers[name] = command
    return {CMD_AUTH: parser}


def handle_auth_cli_cmd(args):
    subcommand = args.auth_sub_cmd
    if subcommand not in _auth_parsers:
        raise CLIUnknownCmdException("expected 'nvflare auth login', 'nvflare auth status', or 'nvflare auth logout'")
    command = f"nvflare auth {subcommand}"
    handle_schema_flag(
        _auth_parsers[subcommand],
        command,
        [f"{command} --kit-id example"],
        getattr(args, "_argv", []),
        mutating=subcommand != "status",
        idempotent=subcommand != "login",
        output_modes=["txt", "json"],
    )
    try:
        report = _AUTH_HANDLERS[subcommand](args)
    except AuthCacheClearError as e:
        output_error_message("AUTH_CACHE_CLEAR_FAILED", message=str(e), hint=e.hint, exit_code=1)
        return
    except StartupKitConfigError as e:
        output_error("STARTUP_KIT_MISSING", exit_code=4, detail=str(e), hint=e.hint)
        return

    if is_json_mode():
        output_ok(report)
    else:
        _print_auth_status(report)


@contextmanager
def _login_output():
    """Reserve stdout for the JSON envelope, including when a provider launches a subprocess."""
    if not is_json_mode():
        yield
        return

    stdout = sys.stdout
    stdout.flush()
    stdout_inheritable = os.get_inheritable(1)
    saved_stdout = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            try:
                yield
            finally:
                # A provider can write buffered output through a retained stdout handle.
                stdout.flush()
    finally:
        try:
            os.dup2(saved_stdout, 1, inheritable=stdout_inheritable)
        finally:
            os.close(saved_stdout)


def _login(args):
    timeout = get_validated_connect_timeout()
    with _login_output():
        username, kit = resolve_admin_user_and_dir_for_args(args)
        session = new_cli_session(
            username=username, startup_kit_location=kit, timeout=timeout, study=args.study, capture_output=False
        )
        try:
            username = session.api.user_name
            snapshot = session.get_session_status()
        finally:
            session.close()

    for field in ("certificate_expires_at", "idle_expires_at", "expires_at"):
        if snapshot.get(field) is not None:
            value = datetime.fromtimestamp(snapshot[field], timezone.utc)
            snapshot[field] = value.isoformat(timespec="seconds").replace("+00:00", "Z")

    return {
        "startup_kit": {"path": kit},
        "identity": {"username": username},
        "study": {"selected": args.study, "server_authorization": "verified"},
        "session_at_login": snapshot,
        "session": {
            "state": "local_connection_closed",
            "detail": "Each one-shot command opens its own server session.",
        },
        "idp": {
            "state": "not_checked",
            "detail": "Sign-in may reuse a cached certificate. Current IdP access is verified at issuance.",
        },
    }


_AUTH_HANDLERS = {"login": _login, "status": inspect_auth_status, "logout": clear_auth_cache}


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
