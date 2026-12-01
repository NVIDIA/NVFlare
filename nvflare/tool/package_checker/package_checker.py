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

import os
import signal
from abc import ABC, abstractmethod
from collections import defaultdict
from enum import Enum, auto
from subprocess import TimeoutExpired

from nvflare.tool.cli_output import print_human
from nvflare.tool.package_checker.check_rule import CHECK_PASSED, CheckResult, CheckRule
from nvflare.tool.package_checker.utils import run_command_in_subprocess, split_by_len


class CheckStatus(Enum):
    PASS = auto()
    PASS_WITH_CLEANUP = auto()
    FAIL_WITH_CLEANUP = auto()
    FAIL = auto()


class PackageChecker(ABC):
    def __init__(self):
        self.report = defaultdict(list)
        self.diagnostics = []
        self.check_len = len("Checks")
        self.problem_len = 80
        self.fix_len = len("How to fix")
        self.dry_run_timeout = 5
        self.package_path = None
        self.rules = []

    @abstractmethod
    def init_rules(self, package_path: str):
        pass

    def init(self, package_path: str):
        if not os.path.exists(package_path):
            raise RuntimeError(f"Package path: {package_path} does not exist.")
        self.package_path = os.path.abspath(package_path)
        self.init_rules(package_path)

    @abstractmethod
    def should_be_checked(self) -> bool:
        """Check if this package should be checked by this checker."""
        pass

    @abstractmethod
    def get_dry_run_command(self) -> str:
        """Returns dry run command."""
        pass

    def get_dry_run_inputs(self):
        return None

    def stop_dry_run(self, force: bool = True):
        # todo: add gracefully shutdown command
        print_human("killing dry run process")
        command = self.get_dry_run_command()
        cmd = f"pkill -9 -f '{command}'"
        process = run_command_in_subprocess(cmd)
        out, err = process.communicate()
        print_human(f"killed dry run process output: {out}")
        print_human(f"killed dry run process err: {err}")

    def check(self, *, credentials_only: bool = False) -> CheckStatus:
        """Checks if the package is runnable on the current system.

        Returns:
            CheckStatus.PASS: checks passed, no dry-run cleanup needed.
            CheckStatus.PASS_WITH_CLEANUP: checks passed, dry-run process needs cleanup.
            CheckStatus.FAIL_WITH_CLEANUP: checks failed, dry-run process needs cleanup.
            CheckStatus.FAIL: checks failed, no dry-run cleanup needed.
        """
        status = CheckStatus.PASS
        try:
            all_passed = True
            for entry in self.rules:
                rules = entry if isinstance(entry, list) else [entry]
                result = CheckResult()
                for rule in rules:
                    if not isinstance(rule, CheckRule) or (credentials_only and not rule.credential_check):
                        continue
                    result = rule(self.package_path, data=result.data)
                    self.add_report(rule.name, result.problem, result.solution)
                    passed = result.problem == CHECK_PASSED
                    if result.code:
                        severity = "info" if passed else ("error" if rule.required else "warning")
                        self.diagnostics.append(
                            {
                                "check": rule.name,
                                "code": result.code,
                                "severity": severity,
                                "message": result.problem,
                                "hint": result.solution,
                            }
                        )
                    if rule.required and not passed:
                        all_passed = False
                        break

            if not all_passed:
                status = CheckStatus.FAIL
            elif not credentials_only:
                status = self.check_dry_run()
        except Exception as e:
            self.add_report(
                "Package Error",
                f"Exception happens in checking: {e}, this package is not in correct format.",
                "Please download a new package.",
            )
            status = CheckStatus.FAIL

        return status

    def check_dry_run(self) -> CheckStatus:
        """Runs dry run command.

        Returns:
            CheckStatus.PASS_WITH_CLEANUP: dry run started successfully and needs cleanup.
            CheckStatus.FAIL_WITH_CLEANUP: dry run started but failed and needs cleanup.
            CheckStatus.FAIL: dry run could not be started.
        """
        command = self.get_dry_run_command()
        dry_run_input = self.get_dry_run_inputs()
        process = None
        try:
            process = run_command_in_subprocess(command)
            if dry_run_input is not None:
                out, _ = process.communicate(input=dry_run_input, timeout=self.dry_run_timeout)
            else:
                out, _ = process.communicate(timeout=self.dry_run_timeout)
            ret_code = process.returncode
            if ret_code == 0:
                self.add_report(
                    "Check dry run",
                    CHECK_PASSED,
                    "N/A",
                )
                return CheckStatus.PASS_WITH_CLEANUP
            else:
                self.add_report(
                    "Check dry run",
                    f"Can't start successfully: {out}",
                    "Please check the error message of dry run.",
                )
                return CheckStatus.FAIL_WITH_CLEANUP
        except TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            # Assumption, preflight check is focused on the connectivity, so we assume all sub-systems should
            # behave as designed if configured correctly.
            # In such case, a dry run for any of the sub systems (server, clients etc.) will
            # run as service forever once started, unless it is asked to stop. Therefore, we will get TimeoutExpired
            # with above assumption, we consider the sub-system as running in good condition if it is started running
            # in give timeout period
            self.add_report(
                "Check dry run",
                CHECK_PASSED,
                "N/A",
            )
            return CheckStatus.PASS_WITH_CLEANUP
        except Exception as e:
            self.add_report(
                "Check dry run",
                f"Can't start successfully: {e}",
                "Please check the error message of dry run.",
            )
            return CheckStatus.FAIL

    def add_report(self, check_name, problem_text: str, fix_text: str):
        self.report[self.package_path].append((check_name, problem_text, fix_text))
        self.check_len = max(self.check_len, len(check_name))
        self.fix_len = max(self.fix_len, len(fix_text))

    def _print_line(self):
        print_human("|" + "-" * (self.check_len + self.problem_len + self.fix_len + 8) + "|")

    def _print_row(self, check, problem, fix):
        print_human(
            "| {check:<{width1}s} | {problems:<{width2}s} | {fix:<{width3}s} |".format(
                check=check,
                problems=problem,
                fix=fix,
                width1=self.check_len,
                width2=self.problem_len,
                width3=self.fix_len,
            )
        )

    def print_report(self):
        total_width = self.check_len + self.problem_len + self.fix_len + 10
        for package_path, results in self.report.items():
            print_human("Checking Package: " + package_path)
            print_human("-" * total_width)
            if results:
                self._print_row("Checks", "Problems", "How to fix")
            else:
                print_human("| {:{}s} |".format("Passed", total_width - 4))
            for row in results:
                self._print_line()
                lines = split_by_len(row[1], max_len=self.problem_len)
                self._print_row(row[0], lines[0], row[2])
                for line in lines[1:]:
                    self._print_row("", line, "")
            print_human("-" * total_width)
            print_human()
