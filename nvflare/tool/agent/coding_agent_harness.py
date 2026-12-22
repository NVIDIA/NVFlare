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

"""CLI configuration and public event parsing for coding agents."""

import json
import re
import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from .coding_agent_auth import CredentialProvider, default_credentials
from .pi_auth import pi_session


@dataclass(frozen=True)
class AgentHarness:
    """An argv-based CLI that reads a prompt on stdin. Never put credentials in command.

    parse_line selects public (label, text) events from one output line. Use "Agent"
    for complete response messages, "Error" for terminal failures and "Incomplete"
    for a response that must be superseded by a complete one. "Approval required"
    stops a non-interactive command immediately. Omit private events.
    A credential_provider receives the harness name on each run and returns the
    CLI's credential environment variables. Omit it to rely on the CLI's login.
    config_env lists non-secret CLI settings to inherit from the host.
    project_root restricts the launch directory for a shared workspace. The exact
    argv token "{project_dir}" expands to the resolved project path.
    For CLIs with a private --export file, parse_export selects public events on exit.
    Set terminal_notice to explain why a notebook command cannot be replayed in a shell.
    """

    name: str
    command: tuple[str, ...]
    parse_line: Callable[[str], Iterable[tuple[str, str]]]
    label: str = ""
    credential_provider: CredentialProvider | None = None
    skills_dir: str = ".agents/skills"
    config_env: tuple[str, ...] = ()
    project_root: Path | None = None
    parse_export: Callable[[dict], Iterable[tuple[str, str]]] | None = None
    terminal_notice: str = ""

    def command_for(self, project: Path) -> tuple[str, ...]:
        if self.project_root and not project.is_relative_to(self.project_root):
            raise ValueError(f"Use a project in the {self.name} workspace {self.project_root}.")
        return tuple(str(project) if arg == "{project_dir}" else arg for arg in self.command)

    def __post_init__(self):
        if (
            not self.name
            or not self.command
            or not isinstance(self.command, tuple)
            or not self.command[0]
            or not all(isinstance(arg, str) for arg in self.command)
        ):
            raise ValueError("Provide a harness name and a command as a tuple of arguments.")
        if not callable(self.parse_line):
            raise ValueError("Provide a callable that selects public events from a line of CLI output.")
        if self.credential_provider is not None and not callable(self.credential_provider):
            raise ValueError("Provide a credential callback or omit it to use the CLI login.")
        if Path(self.skills_dir).is_absolute() or ".." in Path(self.skills_dir).parts:
            raise ValueError("The skills directory must be inside the project.")


def _command_summary(command):
    # A CLI may wrap the command in a login shell. Avoid printing multi-line scripts or file contents.
    try:
        parts = shlex.split(command)
        if len(parts) == 3 and parts[1] in ("-c", "-lc"):
            command = parts[2]
    except ValueError:
        pass
    return command  # The runner masks credentials before shortening the preview.


def public_events(event):
    """Select assistant messages and actions. Omit reasoning, tool output, file contents and session metadata."""
    kind = event.get("type")
    if kind == "turn.started" or (kind == "system" and event.get("subtype") == "init"):
        yield "Connected", "The agent received your prompt."
    elif kind in ("item.started", "item.completed"):
        item = event.get("item", {})
        action = item.get("type")
        if action == "agent_message" and kind == "item.completed":
            yield "Agent", item.get("text", "")
        elif action == "command_execution":
            if kind == "item.started":
                yield "Running", _command_summary(item.get("command", ""))
            elif item.get("exit_code"):
                yield "Command exited", str(item["exit_code"])
        elif action == "file_change" and kind == "item.completed":
            for change in item.get("changes", []):
                yield "File change", change.get("path", "")
        elif action == "mcp_tool_call" and kind == "item.started":
            yield "Tool", item.get("tool", "")
    elif kind == "assistant":
        for block in event.get("message", {}).get("content", []):
            if block.get("type") == "text":
                yield "Agent", block["text"]
            elif block.get("type") == "tool_use":
                tool = block["name"]
                args = block.get("input", {})
                if tool == "Bash":
                    yield "Running", _command_summary(args.get("command", ""))
                elif tool in ("Read", "Write", "Edit", "MultiEdit"):
                    yield tool, args.get("file_path", "")
                elif tool == "Skill":
                    yield tool, args.get("skill", "")
                else:
                    yield "Tool", tool
    elif kind == "result":
        yield "Error" if event.get("is_error") else "Agent", event.get("result", "")
    elif kind in ("turn.failed", "error"):
        # Codex also sends error events during automatic retries. A failed turn is terminal.
        message = event.get("message") or event.get("error", {}).get("message", "Agent error")
        yield ("Error" if kind == "turn.failed" else "Diagnostic"), message


def _json_events(line):
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        # A CLI can write diagnostics to the merged stdout/stderr stream.
        return
    if isinstance(event, dict):
        yield from public_events(event)


CODEX = AgentHarness(
    "codex",
    (
        "codex",
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "-c",
        "sandbox_workspace_write.network_access=true",
        "-",
    ),
    _json_events,
    "Codex",
    credential_provider=default_credentials,
    config_env=("CODEX_HOME", "OPENAI_BASE_URL"),
)
CLAUDE = AgentHarness(
    "claude",
    ("claude", "-p", "--permission-mode", "auto", "--output-format", "stream-json", "--verbose"),
    _json_events,
    "Claude Code",
    credential_provider=default_credentials,
    skills_dir=".claude/skills",
    config_env=(
        "CLAUDE_CONFIG_DIR",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_MODEL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    ),
)


def _action(tool, args):
    # Never display tool arguments, patches, file contents or arbitrary skill names.
    args = args if isinstance(args, dict) else {}
    skill = args.get("skill") if tool == "skill" else None
    if tool in ("read", "read_file"):
        path = Path(str(args.get("path") or args.get("file_path")))
        if path.name == "SKILL.md":
            skill = path.parent.name
    if isinstance(skill, str) and re.fullmatch("nvflare-[a-z0-9-]+", skill):
        return "Skill", skill
    known = ("read", "read_file", "ls", "write", "edit", "skill", "exec", "grep", "glob", "apply_patch")
    return "Tool", tool if tool in known else "Other action"


def _devin_diagnostics(line):
    # Devin can keep retrying after it declines a prompt and eventually exit 0.
    # Never echo the raw stream, including the CLI's suggested permission flags.
    if line.strip().lower().startswith("warning: rejected a tool call that requires confirmation."):
        yield "Approval required", (
            "Devin needs approval that the notebook cannot provide. "
            "Review the project and use Devin interactively to approve individual commands."
        )
    elif "untrusted workspace" in line.lower():
        # Normal output can quote this diagnostic. A successful export supersedes it.
        yield "Incomplete", "Run devin in the project’s parent folder and review workspace trust."


def _devin_export(trace):
    steps = [step for step in trace.get("steps", []) if step.get("source") == "agent"]
    for step in steps:
        for call in step.get("tool_calls") or []:
            yield _action(call.get("function_name"), call.get("arguments"))
    if not steps or steps[-1].get("tool_calls") or not isinstance(steps[-1].get("message"), str):
        yield "Error", "Devin ended without a final response."
    else:
        yield "Agent", steps[-1]["message"]


DEVIN = AgentHarness(
    "devin",
    (
        "devin",
        "--process-model",
        "in-process",
        "--respect-workspace-trust",
        "true",
        "--permission-mode",
        "accept-edits",
        "--model",
        "kimi-k3-low",
        "--verbosity",
        "2",
        "--prompt-file",
        "/dev/stdin",
        "-p",
    ),
    _devin_diagnostics,
    "Devin Local · Kimi K3 Low",
    parse_export=_devin_export,
)
DEVIN_SMART = replace(
    DEVIN,
    command=tuple("smart" if arg == "accept-edits" else arg for arg in DEVIN.command),
    label=f"{DEVIN.label} · Smart",
)


def _pi_events(line, sandbox):
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        # Pi reports setup failures on stderr before its first agent event.
        # Never forward raw diagnostics, which can contain private login details.
        if line.strip() == "No API key found for nvidia-inference.":
            yield "Error", (
                f"Pi found no API key for nvidia-inference in Docker sandbox '{sandbox}'. "
                "Run sign_in_to_pi() in the notebook, then rerun the prompt cell."
            )
        elif line.startswith('Error: Unknown provider "nvidia-inference".'):
            yield "Error", (
                f"Pi needs the nvidia-inference provider in Docker sandbox '{sandbox}'. "
                "Run sign_in_to_pi() in the notebook, then rerun the prompt cell."
            )
        return
    if not isinstance(event, dict):
        return
    kind = event.get("type")
    if kind == "agent_start":
        yield "Connected", "Pi started in Docker Sandbox."
        yield "Incomplete", "Pi ended without a final response."
    elif kind == "tool_execution_start":
        yield _action(event.get("toolName"), event.get("args"))
    elif kind == "tool_execution_end" and event.get("isError"):
        yield "Diagnostic", "Tool failed."
    elif kind == "auto_retry_start":
        yield "Retrying", "Pi is retrying the request."
    elif kind == "auto_retry_end" and event.get("success") is False:
        yield "Error", "Pi could not complete the request after retrying."
    elif kind == "message_end":
        message = event.get("message") or {}
        if message.get("role") != "assistant":
            return
        # Pi may retry after agent_end. Even auto_retry_end(success=True) can
        # follow a truncated response, so only a normal stop supplies an answer.
        reason = message.get("stopReason")
        if reason == "aborted":
            yield "Error", "Pi stopped."
        elif reason == "error":
            yield "Incomplete", "Pi could not complete the request. Check Kimi K3 access in the sandbox."
        elif reason == "length":
            yield "Incomplete", "Pi reached the model output limit. Ask for a shorter response."
        elif reason == "stop":
            text = "".join(block["text"] for block in message.get("content", []) if block.get("type") == "text")
            yield "Agent", text
        else:
            # Tool calls can include commentary that is not a final answer.
            yield "Incomplete", "Pi ended without a final response."
    elif kind == "agent_settled" and event.get("aborted"):
        yield "Error", "Pi stopped."


def pi_sandbox(name: str, workspace: str | Path) -> AgentHarness:
    """Use Pi only in an explicitly provisioned Docker Sandbox with a dedicated shared folder."""
    root = Path(workspace).expanduser()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Provide a local Docker Sandbox name.")
    if not root.is_absolute() or not root.is_dir() or Path.home().resolve().is_relative_to(root.resolve()):
        raise ValueError("Provide the absolute path of a dedicated Pi workspace.")
    flags, credentials = pi_session(name, root.resolve())
    return AgentHarness(
        "pi",
        (
            "sbx",
            "exec",
            "-i",
            *flags,
            "-w",
            "{project_dir}",
            name,
            "timeout",
            "-k",
            "5s",
            "15m",
            "pi",
            "--mode",
            "json",
            "--offline",
            "--no-session",
            "--no-extensions",
            "-e",
            "/opt/nvflare-pi-scope.ts",
            "--no-context-files",
            "--no-prompt-templates",
            "--no-themes",
            "--tools",
            "read,ls,write,edit",
            "--no-approve",
            "--no-skills",
            "--skill",
            ".agents/skills",
            "--provider",
            "nvidia-inference",
            "--model",
            "nvidia/moonshotai/kimi-k3",
            "--thinking",
            "low",
        ),
        lambda line: _pi_events(line, name),
        "Pi · Kimi K3 Low (Docker)",
        credential_provider=credentials,
        project_root=root.resolve(),
        terminal_notice=(
            "Pi is using a notebook session key. The terminal command is unavailable for this run. "
            "To use Pi from a terminal, sign in inside the sandbox."
            if flags
            else ""
        ),
    )
