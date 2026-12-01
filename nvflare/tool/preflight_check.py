# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

from nvflare.tool import cli_output, cli_schema
from nvflare.tool.package_checker import ClientPackageChecker, NVFlareConsolePackageChecker, ServerPackageChecker
from nvflare.tool.package_checker.package_checker import CheckStatus

_preflight_parser = None
_doctor_parser = None


def define_preflight_check_parser(parser):
    global _preflight_parser
    _preflight_parser = parser
    _define_package_check_args(parser, legacy_alias=True)


def define_pki_doctor_parser(parser):
    global _doctor_parser
    _doctor_parser = parser
    parser.description = "Validate local PKI credentials in a provisioned NVFlare startup kit."
    _define_package_check_args(parser)


def _define_package_check_args(parser, *, legacy_alias=False):
    options = ["-p", "--package-path"]
    if legacy_alias:
        options.append("--package_path")
    parser.add_argument(
        *options,
        dest="package_path",
        required=True,
        type=str,
        help="path to a provisioned startup kit",
    )
    parser.add_argument("--schema", action="store_true", help="print command schema as JSON and exit")


def check_packages(args):
    _check_packages(args, _preflight_parser, "nvflare preflight-check")


def check_pki_doctor(args):
    _check_packages(args, _doctor_parser, "nvflare pki doctor", credentials_only=True)


def _check_packages(args, parser, command, *, credentials_only=False):
    cli_schema.handle_schema_flag(
        parser,
        command,
        [f"{command} -p /path/to/package"],
        getattr(args, "_argv", []),
        output_modes=["txt", "json"] if credentials_only else None,
        mutating=False if credentials_only else None,
    )

    if getattr(args, "_raw_sub_command", None) == "preflight_check":
        cli_output.print_human("Note: 'preflight_check' is deprecated; use 'nvflare preflight-check' instead.")
    package_path = args.package_path

    if not os.path.isdir(package_path):
        cli_output.output_error(
            "INVALID_ARGS", exit_code=4, detail=f"package_path {package_path} is not a valid directory"
        )
        return

    if not os.path.isdir(os.path.join(package_path, "startup")):
        cli_output.output_error(
            "INVALID_ARGS", exit_code=4, detail=f"package in {package_path} is not in the correct format"
        )
        return

    package_checkers = [
        ServerPackageChecker(),
        ClientPackageChecker(),
        NVFlareConsolePackageChecker(),
    ]

    checks = []
    overall_pass = True
    has_component = False

    for p in package_checkers:
        p.init(package_path=package_path)
        check_status = CheckStatus.PASS
        if p.should_be_checked():
            has_component = True
            check_status = p.check(credentials_only=True) if credentials_only else p.check()
        elif credentials_only:
            continue
        p.print_report()

        component_name = p.__class__.__name__.replace("PackageChecker", "").lower()
        status = "fail" if check_status in [CheckStatus.FAIL, CheckStatus.FAIL_WITH_CLEANUP] else "pass"
        if status == "fail":
            overall_pass = False
        check_result = {"component": component_name, "status": status}
        details = getattr(p, "last_error", None)
        if isinstance(details, str) and details:
            check_result["details"] = details
        diagnostics = p.diagnostics
        if isinstance(diagnostics, list) and diagnostics:
            check_result["diagnostics"] = diagnostics
        checks.append(check_result)

        if not credentials_only and check_status in (CheckStatus.PASS_WITH_CLEANUP, CheckStatus.FAIL_WITH_CLEANUP):
            p.stop_dry_run(force=check_status == CheckStatus.FAIL_WITH_CLEANUP)

    if credentials_only and not has_component:
        cli_output.output_error(
            "INVALID_ARGS", exit_code=4, detail="No server, client, or administrator startup config found."
        )
        return

    overall = "pass" if overall_pass else "fail"
    result = {"package": os.path.abspath(package_path), "checks": checks, "overall": overall}
    if credentials_only:
        result["scope"] = "credentials"
        result["startup_readiness"] = "not_checked"
        cli_output.print_human(
            "Checked local PKI material. Startup and network checks are available through preflight-check."
        )
    cli_output.output_ok(result, exit_code=0 if overall_pass else 1)


def main():
    parser = argparse.ArgumentParser("nvflare preflight check")
    define_preflight_check_parser(parser)
    args = parser.parse_args()
    check_packages(args)


if __name__ == "__main__":
    main()
