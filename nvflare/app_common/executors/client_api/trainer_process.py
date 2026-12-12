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

"""Process-group lifecycle shared by job and task Client API trainers."""

import os
import signal
import subprocess
import sys
import threading
import time

_KILL_WAIT = 5.0


class TrainerProcess:
    def __init__(self):
        self.process: subprocess.Popen | None = None
        # Retain the process group ID even after the group leader has exited.
        self.pgid: int | None = None
        self._zombie_group_warning_lock = threading.Lock()
        self._zombie_group_warning_logged = False


class TrainerProcessGroup:
    """Group supervision for a trainer launched in its own session."""

    def _process_group_alive(self, trainer: TrainerProcess) -> bool:
        """Return group liveness even when a launcher exits before its workers."""
        process = trainer.process
        if os.name != "posix" or trainer.pgid is None:
            return process is not None and process.poll() is None
        if process is not None:
            process.poll()
        try:
            os.killpg(trainer.pgid, 0)
        except ProcessLookupError:
            return False
        except Exception as e:
            # Probe failure must not let teardown abandon an owned group.
            self.logger.debug(f"cannot probe trainer process group {trainer.pgid}: {e}")
            return True
        if sys.platform == "linux" and process is not None and process.returncode is not None:
            # Linux retains a process group containing only unreaped zombies.
            # Such a group passes killpg(0), but cannot serve tasks/results and
            # cannot be removed by TERM/KILL. On unavailable/incomplete procfs,
            # keep the conservative killpg result.
            live = self._linux_group_has_live_members(trainer.pgid)
            if live is False:
                # A worker may fork while the first /proc snapshot is read.
                live = self._linux_group_has_live_members(trainer.pgid)
                if live is False:
                    with trainer._zombie_group_warning_lock:
                        if not trainer._zombie_group_warning_logged:
                            trainer._zombie_group_warning_logged = True
                            self.logger.warning(
                                f"trainer process group {trainer.pgid} contains only unreaped zombies; "
                                "treating it as exited. Ensure child processes are reaped "
                                "(in containers, use --init or tini); zombies occupy PIDs until reaped."
                            )
            if live is not None:
                return live
        return True

    def _linux_group_has_live_members(self, pgid: int) -> bool | None:
        """Return None when procfs cannot establish the group's state."""
        found_zombie = False
        try:
            with os.scandir("/proc") as entries:
                for entry in entries:
                    if not entry.name.isdecimal():
                        continue
                    try:
                        fields = self._read_linux_proc_stat_fields(f"/proc/{entry.name}/stat")
                        if len(fields) < 4:
                            raise ValueError("incomplete procfs stat")
                        state, _, group, session = fields[:4]
                        group, session = int(group), int(session)
                    except (OSError, ValueError):
                        # An unrelated process may disappear or have an unreadable
                        # stat file. Preserve the conservative result if it might
                        # belong to the trainer group.
                        try:
                            if os.getpgid(int(entry.name)) == pgid:
                                return None
                        except ProcessLookupError:
                            pass
                        except OSError:
                            return None
                        continue
                    if group != pgid or session != pgid:
                        continue
                    if state not in (b"Z", b"X", b"x"):
                        return True
                    # A process leader can be a zombie after pthread_exit()
                    # while other threads in that process keep running.
                    threads_live = self._linux_process_has_live_threads(entry.name)
                    if threads_live is None:
                        return None
                    if threads_live:
                        return True
                    found_zombie = True
        except (OSError, ValueError) as e:
            self.logger.debug(f"cannot inspect trainer process group {pgid} in procfs: {e}")
            return None
        return False if found_zombie else None

    @staticmethod
    def _read_linux_proc_stat_fields(path: str) -> list[bytes]:
        with open(path, "rb") as stat_file:
            stat = stat_file.read()
        # comm can contain arbitrary bytes and ')'; only the suffix has fields.
        end_of_comm = stat.rfind(b")")
        if end_of_comm < 0:
            raise ValueError("missing comm delimiter in procfs stat")
        return stat[end_of_comm + 1 :].split()

    @staticmethod
    def _linux_process_has_live_threads(pid: str) -> bool | None:
        """Return None unless procfs exposes at least one thread state."""
        found_dead = False
        try:
            with os.scandir(f"/proc/{pid}/task") as threads:
                for thread in threads:
                    if not thread.name.isdecimal():
                        continue
                    try:
                        fields = TrainerProcessGroup._read_linux_proc_stat_fields(
                            f"/proc/{pid}/task/{thread.name}/stat"
                        )
                    except FileNotFoundError:
                        continue
                    if not fields:
                        return None
                    if fields[0] not in (b"Z", b"X", b"x"):
                        return True
                    found_dead = True
        except (OSError, ValueError):
            return None
        return False if found_dead else None

    def _await_group_exit(self, trainer: TrainerProcess, timeout: float) -> bool:
        """Waits (bounded) for the whole process group to exit; reaps the leader."""
        deadline = time.monotonic() + timeout
        process = trainer.process
        while True:
            if process is not None and process.poll() is None:
                try:
                    process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            if not self._process_group_alive(trainer):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)

    def _terminate_process_tree(self, trainer: TrainerProcess, grace: float) -> None:
        """Apply SIGTERM, bounded grace, then SIGKILL to the owned process group."""
        if not self._process_group_alive(trainer):
            return
        self.logger.info(f"terminating trainer process group (pgid={trainer.pgid}, grace={grace}s)")
        self._signal_process_tree(trainer, hard=False)
        if self._await_group_exit(trainer, grace):
            return
        self.logger.warning(f"trainer process group (pgid={trainer.pgid}) survived SIGTERM grace; killing")
        self._signal_process_tree(trainer, hard=True)
        if not self._await_group_exit(trainer, _KILL_WAIT):
            self.logger.error(f"trainer process group (pgid={trainer.pgid}) did not die after SIGKILL")

    def _signal_process_tree(self, trainer: TrainerProcess, hard: bool) -> None:
        """Soft (SIGTERM/terminate) or hard (SIGKILL/kill) signal to the trainer process/group."""
        if os.name == "posix" and trainer.pgid is not None:
            try:
                os.killpg(trainer.pgid, signal.SIGKILL if hard else signal.SIGTERM)
                return
            except ProcessLookupError:
                return
            except Exception as e:
                self.logger.debug(f"failed to signal trainer process group: {e}")
        process = trainer.process
        if process is None or process.poll() is not None:
            return
        try:
            if hard:
                process.kill()
            else:
                process.terminate()
        except Exception as e:
            self.logger.debug(f"failed to signal trainer process: {e}")
