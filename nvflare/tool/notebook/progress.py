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

"""Elapsed time and activity for synchronous notebook operations."""

import time
from contextlib import contextmanager
from html import escape
from threading import Event, Thread


class Progress:
    """Display widget once, then use track() around each operation and report intermediate steps."""

    def __init__(self, label: str = "Task"):
        import ipywidgets as widgets

        self.label = label
        self.activity = widgets.HTML()
        self.status = widgets.HTML(layout=widgets.Layout(margin="0 8px"))
        self.elapsed = widgets.Label()
        self.widget = widgets.HBox(
            [self.activity, self.status, self.elapsed], layout=widgets.Layout(flex_flow="row wrap")
        )

    def update(self, message: str) -> None:
        self.status.value = f"<b>{escape(message)}</b>"

    @contextmanager
    def track(self, finished: str = ""):
        """Yield a status callback. Stop the timer on success, failure or interruption."""
        started = time.monotonic()
        done = Event()

        def tick():
            while not done.wait(1):
                self.elapsed.value = f"{int(time.monotonic() - started)}s elapsed"

        timer = Thread(target=tick, daemon=True)
        self.activity.value = (
            f'<progress aria-label="{escape(self.label)} running" style="width:8em;vertical-align:middle"></progress>'
        )
        self.elapsed.value = "0s elapsed"
        self.update(f"{self.label} running")
        try:
            timer.start()
            yield self.update
        except KeyboardInterrupt:
            self.update(f"{self.label} interrupted")
            raise
        except Exception:
            self.update(f"{self.label} failed")
            raise
        else:
            self.update(f"✓ {self.label} complete")
            if finished:
                self.status.value += f" · {escape(finished)}"
        finally:
            done.set()
            self.activity.value = ""
            if timer.is_alive():
                timer.join()
            self.elapsed.value = f"{time.monotonic() - started:.1f}s elapsed"
