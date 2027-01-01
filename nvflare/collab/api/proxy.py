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
from collections.abc import Mapping, Sequence

from nvflare.collab.api._invocation import _InvocationDispatcher
from nvflare.collab.api.call_utils import check_call_args
from nvflare.collab.api.exceptions import CollabCallError, RunAborted
from nvflare.collab.api.publish_interface import PublishInterface
from nvflare.fuel.utils.log_utils import get_obj_logger

from .call_opt import DEFAULT_CALL_TIMEOUT, CallOption


class _ProxyCall:

    def __init__(
        self,
        proxy,
        expect_result: bool = True,
        timeout: float = DEFAULT_CALL_TIMEOUT,
        optional: bool = False,
        secure: bool = False,
        target: str = None,
        *,
        enable_tensor_disk_offload: bool = False,
    ):
        self.proxy = proxy
        self.call_opt = CallOption(
            expect_result=expect_result,
            blocking=expect_result,
            timeout=timeout,
            optional=optional,
            secure=secure,
            target=target,
            enable_tensor_disk_offload=enable_tensor_disk_offload,
        )

    def __getattr__(self, func_name):
        if func_name.startswith("_"):
            raise AttributeError(func_name)

        def method(*args, **kwargs):
            return self.proxy.call_func(self.call_opt, func_name, args, kwargs)

        return method


class Proxy:

    def __init__(
        self,
        app,
        target_name,
        target_fqn: str,
        backend: _InvocationDispatcher,
        target_interface: PublishInterface | Mapping[str, Sequence] | None,
    ):
        """The Proxy represents a target in the App."""
        self.app = app
        self.target_name = target_name
        self.fqn = target_fqn  # fully qualified name of the target in hierarchy
        self.backend = backend
        self.caller_name = app.name
        self.target_interface = PublishInterface.from_dict(target_interface)
        self.children = {}  # child proxies
        self.logger = get_obj_logger(self)

    def __call__(
        self,
        expect_result: bool = True,
        timeout: float = DEFAULT_CALL_TIMEOUT,
        optional: bool = False,
        secure: bool = False,
        target: str = None,
        *,
        enable_tensor_disk_offload: bool = False,
    ):
        """Set options for the next published call to this target.

        Calls normally queue per receiving object. When a delivery waits
        for a result from the same object in the same job cell, it can run
        the nested call on the waiting thread.

        Args:
            expect_result: Whether to wait for a result. False sends a fire-and-forget call.
            timeout: Result timeout in seconds. A finite timeout also limits time in the receiver's
                queue for a result-producing CellNet call. A timed-out call can still execute or finish.
            optional: Whether to log a call failure and return None.
            secure: Whether to use point-to-point secure messaging.
            target: Name of the Collab object to call at the site.
            enable_tensor_disk_offload: receive supported streamed reply tensors on local disk.

        Returns:
            A callable proxy with the given options.
        """
        return _ProxyCall(
            proxy=self,
            expect_result=expect_result,
            timeout=timeout,
            optional=optional,
            secure=secure,
            target=target,
            enable_tensor_disk_offload=enable_tensor_disk_offload,
        )

    @property
    def name(self):
        return self.target_name

    def add_child(self, name, p):
        self.children[name] = p
        setattr(self, name, p)

    def get_child(self, name):
        """Get the specified child proxy.

        Args:
            name: name of the child proxy.

        Returns: the child proxy if defined.

        """
        return self.children.get(name)

    def _find_interface(self, func_name):
        """Find interface for specified func name.

        Args:
            func_name: name of the func.

        Returns: the proxy that the func belongs to, the func interface.

        Notes: the proxy represents a remote object. The remote object could have sub-objects. In this case,
        the proxy will have child proxies, each representing a sub-object.

        We first try to find the interface from the proxy itself. If not found, we try to find it from child proxies.

        """
        # self.logger.debug(f"trying to find interface for {func_name}")
        # Note: a zero-arg method has an empty params list, so "no entry" must be
        # distinguished from "no params" with an explicit None check.
        args = self.target_interface.get_method(func_name)
        if args is not None:
            return self, args

        # try children
        the_args = None
        the_proxy = None
        the_name = None
        for n, c in self.children.items():
            args = c.target_interface.get_method(func_name)
            if args is None:
                continue

            # self.logger.debug(f"found interface for func {func_name}: defined in child {n}")

            if not the_proxy:
                the_name = n
                the_proxy = c
                the_args = args
            else:
                # already found a child proxy that has this func - ambiguity
                raise RuntimeError(
                    f"multiple collab objects ({the_name} and {n}) have {func_name}: please use qualified call"
                )
        return the_proxy, the_args

    def adjust_func_args(self, func_name, args, kwargs):
        """Based on specified args and kwargs, this method finds corresponding keywords for all positional
        args based on the interface of the func, and then moves the positional args into kwargs.

        Once done, all args will have keywords, which makes it easy for call filters to identify the args to process.

        Args:
            func_name: name of the func.
            args: positional arg values.
            kwargs: keyword arg values

        Returns: the proxy that the func belongs to, interface of the func, empty args, and new kwargs

        """
        call_args = args
        call_kwargs = kwargs

        # find the proxy and interface for the func
        p, func_itf = self._find_interface(func_name)
        if not p:
            raise RuntimeError(f"target {self.target_name} does not have method '{func_name}'")

        if func_itf is not None:
            # Bind against the remote signature before transport, then convert
            # positional values to names so filters can identify every value.
            call_kwargs = func_itf.bind(args, kwargs)
            call_args = []

        return p, func_itf, call_args, call_kwargs

    def call_func(self, call_opt: CallOption, func_name, args, kwargs):
        """Call the specified function with call options.

        Args:
            call_opt: call option that controls the call behavior.
            func_name: name of func to be called.
            args: args to be passed to the func.
            kwargs: kwargs to be passed to the func.

        Returns: result of the function, or None when an optional call fails.

        """
        p = self
        try:
            if call_opt.target:
                child = self.get_child(call_opt.target)
                if not child:
                    raise RuntimeError(
                        f"site {self.name} does not have collab target named '{call_opt.target}': "
                        f"make sure to use correct target when calling '{func_name}'."
                    )
                p = child

            p, func_itf, call_args, call_kwargs = p.adjust_func_args(func_name, args, kwargs)
            with p.app.new_context(self.caller_name, self.name) as ctx:
                check_call_args(func_name, func_itf, call_args, call_kwargs)

                result = p.backend.call_target(ctx, p.target_name, call_opt, func_name, *call_args, **call_kwargs)
                if isinstance(result, Exception):
                    raise result

                return result
        except RunAborted:
            # A runtime abort is not a per-site call failure and must never be
            # suppressed by optional-call semantics.
            raise
        except Exception as ex:
            if isinstance(ex, CollabCallError):
                call_error = ex
            else:
                call_error = CollabCallError(p.target_name, func_name, ex)
            if call_opt.optional:
                self.logger.warning(f"optional {call_error}")
                return None
            if call_error is ex:
                raise
            raise call_error from ex
        finally:
            # Raised errors reference this frame through their traceback.
            # Drop local aliases so a caught error cannot keep the caller alive.
            result = call_error = None

    def __getattr__(self, func_name):
        """
        This method is called when the proxy is invoked to perform the specified func without any call options.
        In this case, we use a CallOpt with default values.
        """

        if func_name.startswith("_"):
            raise AttributeError(func_name)

        def method(*args, **kwargs):
            return self.call_func(CallOption(), func_name, args, kwargs)

        return method
