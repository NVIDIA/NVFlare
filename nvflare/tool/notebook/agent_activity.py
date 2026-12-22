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

"""Show public coding agent activity and a terminal example in Jupyter."""

import shlex
import time
from collections import deque
from contextvars import ContextVar
from html import escape
from pathlib import Path
from queue import Empty, Queue
from threading import Event

# JupyterLab stops routing display messages once the initiating click returns.
# Address the originating Output widget explicitly for a background turn.
_panel_output = ContextVar("panel_output", default=None)


def panel_display(*items):
    output = _panel_output.get()
    if output is None:
        from IPython.display import display

        display(*items)
    else:
        for item in items:
            output.append_display_data(item)


def panel_print(message, *, flush=False):
    output = _panel_output.get()
    if output is None:
        print(message, flush=flush)
    else:
        output.append_stdout(str(message) + "\n")


def _terminal_command(command, project, prompt, simulator_workspace=None):
    """Replay the CLI and prompt using a saved login, without copying kernel or shell secrets."""
    workspace = ""
    if simulator_workspace is not None:
        path = Path(simulator_workspace).expanduser().resolve()
        workspace = f" NVFLARE_SIMULATOR_WORKSPACE_ROOT={shlex.quote(str(path))}"
    return (
        f"(\ncd {shlex.quote(str(project))} &&\n"
        f"printf %s {shlex.quote(prompt)} |\n"
        f'/usr/bin/env -i HOME="$HOME" PATH="$PATH"{workspace} {shlex.join(command)}\n)'
    )


class Activity:
    """Keep recent actions visible while the notebook waits for the CLI."""

    def __init__(self, harness, project, prompt, simulator_workspace=None, *, interactive=False):
        import ipywidgets as widgets

        self.started = time.monotonic()
        self.name = escape(harness.label or harness.name)
        self.wait_for_export = harness.parse_export is not None
        command = harness.command_for(project)
        self.entries = deque(maxlen=6)
        self.earlier = 0
        self.last_label = None
        self.elapsed = widgets.HTML()
        self.view = widgets.HTML()
        if harness.terminal_notice:
            terminal = widgets.HTML(escape(harness.terminal_notice))
            self.update("Starting", harness.label or harness.name)
        else:
            if interactive:
                # Keep the prompt out of shell history and process arguments.
                command = command[: command.index("--verbosity")]
                script = f"(cd {shlex.quote(str(project))} && {shlex.join(command)})"
                note = (
                    "Paste your prompt in Devin. The terminal uses its own environment, login and workspace settings."
                )
            else:
                script = _terminal_command(command, project, prompt, simulator_workspace)
                note = (
                    "Activate the same Python environment and use a saved CLI login. "
                    "The command passes only HOME, PATH and any simulator workspace. "
                    "It omits API keys, notebook credentials and other environment settings."
                )
            terminal = widgets.HTML(
                "<details><summary>See the terminal command</summary>"
                "This starts another run in the same project and may incur charges. "
                f"{note}"
                f"<pre style='white-space:pre-wrap'>{escape(script)}</pre></details>"
            )
            if interactive:
                self.wait_for_export = False
            self.update("Starting", f"Devin · {project}" if interactive else shlex.join(command))
        panel_display(terminal, self.elapsed, self.view)

    def update(self, label=None, detail=""):
        # The notebook prints the runner's exception below the feed. Show its
        # final status here without repeating the same diagnostic three times.
        if label == "Error":
            return
        if label == "Stopped":
            detail = ""
        seconds = int(time.monotonic() - self.started)
        self.elapsed.value = f"<b>{self.name}</b> · {seconds}s elapsed"
        if not label:
            return
        if label == "Finished" and self.last_label == "Agent":
            # The final response appears below the activity feed.
            self.entries.pop()
        if len(self.entries) == self.entries.maxlen:
            self.earlier += 1
        self.last_label = label
        preview = detail[:420] + ("…" if len(detail) > 420 else "")
        self.entries.append(
            f"<div style='overflow-wrap:anywhere'>{seconds}s · <b>{escape(label)}</b> {escape(preview)}</div>"
        )
        history = f"<small>{self.earlier} earlier actions</small>" if self.earlier else ""
        waiting = ""
        if self.wait_for_export and self.last_label == "Starting":
            waiting = "<p>Waiting for the CLI to report its actions on exit. Use Kernel → Interrupt Kernel to stop.</p>"
        self.view.value = waiting + history + "".join(self.entries)


class DevinApproval:
    """Keep the learner's shell approval choice local to one Devin turn."""

    def __init__(self, project, update):
        import ipywidgets as widgets

        self.project = project
        self.update = update
        self.stopped = Event()
        self.allow_all = Event()
        self.request = widgets.VBox()
        self.ask_each = widgets.Button(description="Ask each time")
        self.ask_each.on_click(self._reset)
        self.automatic = widgets.HBox(
            [widgets.HTML("<b>Automatically allowing shell commands for this run.</b>"), self.ask_each],
            layout=widgets.Layout(display="none", flex_flow="row wrap"),
        )
        self.stop = widgets.Button(description="Stop Devin", icon="stop")
        self.stop.on_click(self._stop)
        panel_display(widgets.VBox([self.request, self.automatic, self.stop]))

    def _reset(self, button=None):
        self.allow_all.clear()
        self.automatic.layout.display = "none"

    def _stop(self, button):
        self.stopped.set()
        self._reset()
        button.disabled = True
        button.description = "Stopping…"

    def ask(self, command, check):
        import ipywidgets as widgets

        # ACP still validates each command and sends only single-use replies.
        if self.allow_all.is_set():
            check()
            if self.allow_all.is_set():
                self.update("Allowed automatically", "Shell command for this run.")
                return True

        reply = Queue()
        allow = widgets.Button(description="Allow once", button_style="primary")
        deny = widgets.Button(description="Deny")
        remaining = widgets.Button(
            description="Allow all for this run", button_style="warning", layout=widgets.Layout(width="auto")
        )
        buttons = (deny, allow, remaining)

        def answer(button):
            if not button.disabled:
                for option in buttons:
                    option.disabled = True
                reply.put(button)

        for button in buttons:
            button.on_click(answer)
        self.update("Waiting for you", "Review the command below.")
        self.request.children = (
            widgets.HTML(
                "<b>Allow Devin to run this command on the Jupyter host?</b>"
                f"<p>Project: <code>{escape(str(self.project))}</code></p>"
                f"<pre style='white-space:pre-wrap;overflow-wrap:anywhere'>{escape(command)}</pre>"
                "Review this command and any scripts it runs. <b>Allow all for this run</b> also lets Devin run "
                "future shell commands with your permissions on this host without asking again."
            ),
            widgets.HBox(buttons, layout=widgets.Layout(flex_flow="row wrap")),
        )
        try:
            while True:
                try:
                    choice = reply.get(timeout=min(0.5, check()))
                    check()
                    if choice is remaining:
                        self.allow_all.set()
                        self.automatic.layout.display = "flex"
                        self.update("Allowed for this run", "Choose Ask each time to resume review.")
                    else:
                        self.update("Allowed once" if choice is allow else "Denied", "Waiting for Devin.")
                    return choice is allow or choice is remaining
                except Empty:
                    self.update()
        finally:
            summary, row = self.request.children
            self.request.children = ()
            summary.value = ""
            summary.close()
            row.close()
            for button in buttons:
                button.on_click(answer, remove=True)
                button.close()

    def close(self):
        self._reset()
        self.ask_each.on_click(self._reset, remove=True)
        self.ask_each.close()
        self.stop.disabled = True
        self.stop.on_click(self._stop, remove=True)
        self.stop.close()
