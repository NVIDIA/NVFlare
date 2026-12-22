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

"""Render controls for a user-supplied prompt in a trusted project."""

import asyncio
import os
import shutil
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import replace
from html import escape
from pathlib import Path
from threading import Thread

from nvflare.tool.agent.coding_agent_auth import executable_path, redact, resolve_credentials
from nvflare.tool.agent.coding_agent_harness import CLAUDE, CODEX, DEVIN, DEVIN_SMART, AgentHarness, pi_sandbox
from nvflare.tool.agent.coding_agent_runner import AgentApprovalRequired, require_cli, run_coding_agent
from nvflare.tool.agent.devin_acp import interactive_devin, run_devin

from .agent_activity import Activity, DevinApproval, _panel_output, panel_display, panel_print


def _interactive(harness):
    # A notebook can replace the login provider without losing approvals.
    return harness.parse_line is DEVIN.parse_line and harness.command in (DEVIN.command, DEVIN_SMART.command)


def _offers_smart(harness):
    return _interactive(harness) and harness.command == DEVIN.command


def available_harnesses(project_dir: str | Path | None = None) -> tuple[AgentHarness, ...]:
    """Discover enabled local commands without starting a CLI or checking a login."""
    enabled = {name.strip() for name in os.getenv("NVFLARE_NOTEBOOK_AGENTS", "codex,devin,pi").split(",")}
    candidates = [CODEX, CLAUDE]
    if os.name == "posix":
        candidates.append(DEVIN)
        sandbox = os.getenv("NVFLARE_PI_SANDBOX")
        workspace = os.getenv("NVFLARE_PI_WORKSPACE")
        if "pi" in enabled and sandbox and workspace:
            try:
                candidates.append(pi_sandbox(sandbox, workspace))
            except ValueError as exc:
                print(f"Pi unavailable. {exc}")
    project = Path(project_dir).expanduser().resolve() if project_dir is not None else None
    return tuple(
        h
        for h in candidates
        if h.name in enabled
        and (not project or not h.project_root or project.is_relative_to(h.project_root))
        and shutil.which(h.command[0], path=executable_path())
    )


def run_with_activity(prompt, *, harness, project_dir, simulator_workspace=None, credentials=None):
    """Display the invocation, live public activity and final response."""
    project = Path(project_dir).expanduser().resolve()
    if not prompt.strip():
        raise ValueError("Enter a prompt before starting an agent.")
    executable = require_cli(harness)
    if credentials is None:
        credentials = resolve_credentials(harness.name, harness.credential_provider)
    # Use the same snapshot for the preview and the child, including rotating credentials.
    interactive = _interactive(harness)
    harness = replace(harness, command=(executable, *harness.command[1:]), credential_provider=lambda _: credentials)
    activity = Activity(harness, project, redact(prompt, credentials), simulator_workspace, interactive=interactive)
    try:
        if interactive:
            controls = DevinApproval(project, activity.update)
            try:
                result = run_devin(
                    prompt,
                    interactive_devin(harness),
                    project,
                    simulator_workspace,
                    activity.update,
                    controls.ask,
                    controls.stopped.is_set,
                )
            finally:
                controls.close()
            activity.update("Finished")
        else:
            result = run_coding_agent(
                prompt,
                harness=harness,
                project_dir=project,
                simulator_workspace=simulator_workspace,
                on_event=activity.update,
            )
    except (Exception, KeyboardInterrupt):
        if activity.last_label != "Stopped":
            activity.update("Stopped")
        raise
    if result and len(result) > 5000:
        from IPython.display import HTML

        panel_display(HTML(f"<pre style='max-height:24em;overflow:auto;white-space:pre-wrap'>{escape(result)}</pre>"))
    elif result:
        panel_print(result)
    return result


def show_agent_buttons(on_run, harnesses=None, *, project_dir=None):
    """Only a click invokes on_run(harness). It may return trusted HTML for the panel header."""
    import ipywidgets as widgets
    from IPython.display import display

    if harnesses is None:
        harnesses = available_harnesses(project_dir)
        if not harnesses:
            print("No enabled agent CLI found. Check the kernel host setup and rerun this cell.")
            return
    if not harnesses:
        raise ValueError("Supply at least one agent harness.")
    output = widgets.Output()
    header = widgets.HTML()
    row = widgets.HBox(layout=widgets.Layout(flex_flow="row wrap"))
    smart = None
    if any(_offers_smart(h) for h in harnesses):
        smart = widgets.Checkbox(
            value=False,
            description="Use Devin Smart for one run",
            indent=False,
            layout=widgets.Layout(width="auto"),
            style={"description_width": "initial"},
        )

    def render():
        options = {
            widgets.Button(description=f"Run with {h.label or h.name}", layout=widgets.Layout(width="auto")): h
            for h in harnesses
        }

        def start(button):
            # Detach the whole group before launching so queued clicks cannot start a second paid run.
            for option in options:
                option.on_click(start, remove=True)
                option.disabled = True
            selected = options[button]
            if smart is not None:
                if _offers_smart(selected) and smart.value is True:
                    selected = replace(
                        selected, command=DEVIN_SMART.command, label=f"{selected.label or selected.name} · Smart"
                    )
                smart.value = False
                smart.disabled = True
            if _interactive(selected):
                # A blocking click handler cannot receive approval clicks.
                # Send the worker's output directly to the initiating panel.
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    pass
                else:
                    output.outputs = ()
                    Thread(target=execute, args=(selected, True), daemon=True).start()
                    return
            execute(selected)

        def execute(selected, background=False):
            with nullcontext() if background else output:
                if background:
                    _panel_output.set(output)
                else:
                    output.clear_output(wait=True)
                try:
                    header.value = ""
                    header.value = on_run(selected) or ""
                except KeyboardInterrupt:
                    panel_print("Agent run interrupted.")
                except AgentApprovalRequired as exc:
                    panel_print(redact(str(exc)))
                except Exception as exc:
                    panel_print(f"Could not run the agent. {redact(str(exc))}")
                finally:
                    if smart is not None:
                        smart.disabled = False
                    render()
                    for option in options:
                        option.close()

        for button in options:
            button.on_click(start)
        row.children = tuple(options)

    render()
    commands = " · ".join(
        f"<b>{escape(h.label or h.name)}</b> runs <code>{'devin acp' if _interactive(h) else escape(' '.join(h.command[:2]))}</code>"
        for h in harnesses
    )
    hint = widgets.HTML(
        "<b>Edited the prompt?</b> Run the cell again before clicking. Each click may incur charges. "
        "Agents can send context, edit files and run commands. " + commands
    )
    if smart is not None:
        hint = widgets.VBox(
            [
                hint,
                widgets.HTML(
                    "Devin can edit project files. Review shell requests here or allow them for this run. "
                    "Smart lets a model approve commands and web requests on this host."
                ),
                smart,
            ]
        )
    display(widgets.VBox([hint, row, header, output]))


def agent_panel(
    prompt: str,
    project_dir: str | Path,
    *,
    harnesses: Sequence[AgentHarness] | None = None,
    on_result: Callable[[str], None] | None = None,
) -> None:
    """Display one button per harness. The project and prompt are fixed when the cell runs.

    Pass a trusted project with its skills already installed. A click runs that CLI with
    its configured model and permissions. on_result receives the final nonempty text response.
    """
    project = Path(project_dir).expanduser().resolve()

    def submit(harness):
        response = run_with_activity(prompt, harness=harness, project_dir=project)
        if on_result is not None:
            if not response:
                panel_print("The agent finished without a text response. Check the harness event format.")
                return
            try:
                on_result(response)
            except Exception as exc:
                # A downstream failure should not suggest repeating a successful, potentially paid call.
                panel_print(f"The agent finished. The result callback failed ({type(exc).__name__}).")

    show_agent_buttons(submit, harnesses, project_dir=project)
