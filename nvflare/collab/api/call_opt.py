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
DEFAULT_CALL_TIMEOUT = 60.0


class CallOption:

    def __init__(
        self,
        expect_result: bool = True,
        blocking: bool = True,
        timeout: float = DEFAULT_CALL_TIMEOUT,
        secure: bool = False,
        optional: bool = False,
        target=None,
        parallel=0,
        *,
        enable_tensor_disk_offload: bool = False,
    ):
        """CallOption defines behavior of a collab call.

        Args:
            expect_result: whether result is expected from the remote object.
            blocking: with expect_result=True, whether a group call waits for all outcomes and response callbacks
                before returning re-iterable results. If False, return a live, single-pass result stream.
            timeout: per-call result timeout in seconds. For a result-producing CellNet call, a finite
                timeout also sets a receiver queue deadline at dispatch. A timed-out call can still
                execute or finish.
            secure: whether to use P2P secure messaging.
            optional: whether the call is optional.
            target: name of the collab object to be called.
            parallel: maximum number of calls that may remain in flight at once.
            enable_tensor_disk_offload: receive supported streamed reply tensors on local disk.
        """
        if not isinstance(enable_tensor_disk_offload, bool):
            raise TypeError("enable_tensor_disk_offload must be a bool")
        if enable_tensor_disk_offload and not expect_result:
            raise ValueError("enable_tensor_disk_offload requires expect_result=True")

        self.expect_result = expect_result
        self.enable_tensor_disk_offload = enable_tensor_disk_offload
        self.blocking = blocking
        self.timeout = timeout
        self.secure = secure
        self.optional = optional
        self.target = target
        self.parallel = parallel

        if not self.expect_result:
            # fire and forget - no need to control parallel
            self.parallel = 0

    def __str__(self):
        return (
            f"expect_result={self.expect_result} blocking={self.blocking} timeout={self.timeout} "
            f"secure={self.secure} optional={self.optional} target={self.target} parallel={self.parallel} "
            f"enable_tensor_disk_offload={self.enable_tensor_disk_offload}"
        )
