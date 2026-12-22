# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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


from concurrent.futures import CancelledError

# These constructors accept a standalone message and cannot retain user objects.
_LOCAL_CAUSE_TYPES = (
    AssertionError,
    CancelledError,
    ConnectionError,
    FileNotFoundError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _cause_message(cause):
    try:
        return str(cause)
    except Exception:
        return "<message unavailable>"


def _detached_call_cause(cause):
    message = _cause_message(cause)
    cause_class = type(cause)
    if any(cause_class is candidate for candidate in _LOCAL_CAUSE_TYPES):
        return cause_class(message)
    return message


class RunAborted(Exception):
    """Raised when a Collab run is aborted."""

    pass


class CollabCallError(Exception):
    """Raised when a call to a Collab function fails."""

    def __init__(
        self,
        site: str,
        func_name: str,
        cause,
        cause_type: str = None,
        remote_traceback: str = None,
    ):
        """Create an error for a failed Collab call.

        Args:
            site: The logical site name or fully qualified ``<site>.<object>`` target.
                The legacy ``site`` attribute always contains only the site prefix.
        """
        self.target_name = site
        self.site = site.split(".", 1)[0]
        self.func_name = func_name
        self.cause = cause
        self.cause_type = cause_type or type(cause).__name__
        self.remote_traceback = remote_traceback
        super().__init__(f"call to {self.target_name}.{func_name} failed: {_cause_message(cause)}")
