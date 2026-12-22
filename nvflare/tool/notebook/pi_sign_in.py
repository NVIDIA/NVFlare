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

"""Prompt for Pi credentials only after an explicit notebook action."""

from html import escape

from nvflare.tool.agent.pi_auth import pi_login_options


def pi_sign_in_panel(name, workspace):
    """Return a sign-in widget. No model or exercise is started by these controls."""
    import ipywidgets as widgets
    from traitlets import Unicode

    class KeyInput(widgets.Password):
        # The standard Password widget masks the display but echoes the value
        # to other clients and includes it in exported widget state.
        value = Unicode().tag(sync=True, echo_update=False, to_json=lambda value, widget: "")

    names, sign_in = pi_login_options(name, workspace)
    target = escape(name)
    notice = widgets.HTML(
        f"<b>Sign in to Pi in {target}</b><br>"
        "Choose a trusted source or enter an NVIDIA Inference API key. The key passes through "
        f"this kernel to <b>{target}</b> for this session. Use a private notebook and trusted sandboxes."
    )
    source = widgets.Dropdown(
        options=[("Choose a login…", None), ("This Jupyter host", "")] + [(f"Sandbox · {n}", n) for n in names],
        description="Source",
    )
    reuse = widgets.Button(description="Use existing login", disabled=True, button_style="primary")
    enter = widgets.Button(description="Enter API key")
    cancel = widgets.Button(description="Cancel")
    key = KeyInput(description="API key", continuous_update=False, placeholder="NVIDIA Inference API key")
    submit = widgets.Button(description="Sign in", button_style="primary")
    status = widgets.HTML()
    row = widgets.HBox([source, reuse, enter, cancel], layout=widgets.Layout(flex_flow="row wrap"))
    panel = widgets.VBox([notice, row, status])

    def select(change):
        reuse.disabled = change["new"] is None

    def finish(message):
        status.value = message
        panel.children = (status,)
        source.unobserve(select, names="value")
        for control in (reuse, enter, submit, cancel):
            control.on_click(click, remove=True)
            control.close()
        key.close()
        source.close()
        notice.close()
        row.close()

    def click(button):
        if button.disabled:
            return
        if button is cancel:
            key.value = ""
            finish("Sign-in cancelled. No exercise started.")
            return
        if button is enter:
            row.children = (key, submit, cancel)
            status.value = "Enter the key in the masked field and click Sign in."
            return
        if button is submit and not key.value.strip():
            status.value = "Enter an API key or click Cancel."
            return
        button.disabled = True
        status.value = "Checking Pi sign-in…"
        try:
            if button is submit:
                value, key.value = key.value.strip(), ""
                sign_in(key=value)
            elif source.value is not None:
                sign_in(from_sandbox=source.value or None)
            else:
                return
        except (RuntimeError, ValueError) as exc:
            status.value = escape(str(exc))
            return
        except Exception:
            # CLI errors can contain credentials or other private diagnostics.
            status.value = "Pi could not sign in. Check Docker and the selected login, then try again."
            return
        finally:
            key.value = ""
            button.disabled = False
        finish(f"Pi is ready in <b>{target}</b>. Click <b>Run with Pi</b> again to start the exercise.")

    source.observe(select, names="value")
    for control in (reuse, enter, submit, cancel):
        control.on_click(click)
    return panel
