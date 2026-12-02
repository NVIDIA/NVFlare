# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import random
import sys
import threading
import time
from typing import NamedTuple, Tuple

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import NotAuthenticated
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.app_opt.confidential_computing.cc_authorizer import CCAuthorizer, CCTokenGenerateError
from nvflare.app_opt.confidential_computing.cc_timeouts import resolve_token_timeouts
from nvflare.fuel.f3.cellnet.core_cell import make_reply
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.utils.admin_name_utils import is_valid_admin_client_name
from nvflare.private.defs import ClientType, new_cell_message
from nvflare.private.fed.server.training_cmds import TrainingCommandModule

CC_TOKEN = "_cc_token"
CC_ISSUER = "_cc_issuer"
CC_NAMESPACE = "_cc_namespace"
CC_INFO = "_cc_info"
CC_TOKEN_VALIDATED = "_cc_token_validated"
CC_VERIFY_ERROR = "_cc_verify_error"

CC_ISSUER_ID = "issuer_id"
TOKEN_GENERATION_TIME = "token_generation_time"
TOKEN_EXPIRATION = "token_expiration"

CC_VERIFICATION_FAILED = "not meeting CC requirements"


class VerificationResult(NamedTuple):
    verified: dict[str, bool]
    errors: list[str]

    @property
    def error(self) -> str:
        return "Participant " + ",".join(self.errors) + CC_VERIFICATION_FAILED if self.errors else ""


# Dedicated CC validation channel and topics
CC_CHANNEL = "cc_validation"
CC_TOPIC_REQUEST_TOKEN = "request_fresh_token"
CC_TOPIC_GET_SITES = "get_sites"
_CC_STARTUP_GRACE_SECONDS = 600.0


class _RequiredCCParticipantsMissing(RuntimeError):
    """Discovery is well formed, but required participants have not all registered."""


class CCManager(FLComponent):
    def __init__(
        self,
        cc_issuers_conf: list[dict[str, str]],
        cc_verifier_ids: list[str],
        verify_frequency: int = 600,
        cc_enabled_sites: list[str] = [],
        get_site_request_timeout: float = 10.0,
        get_token_request_timeout: float = 45.0,
        registration_token_timeout: float = 300.0,
        refresh_token_timeout: float | None = None,
        required_site_verifier_ids: dict[str, list[str]] | None = None,
        require_site_binding: bool = False,
    ):
        """Manage all confidential computing related tasks.

        This manager does the following tasks:
            1. Obtains and attaches its own CC tokens.
            2. Validates CC tokens received from other sites.
            3. Prevents system startup if CC validation fails.
            4. Periodically re-validates all CC tokens and shuts down
               the system if validation fails (e.g., due to expired or invalid tokens).

        Note:
            arguments example:
                "cc_issuers_conf": [
                    {
                        "issuer_id": "mock_authorizer",
                        "token_expiration": 100
                    }
                ],
                "cc_verifier_ids": [
                    "mock_authorizer"
                ],
                "verify_frequency": 120,
                "cc_enabled_sites": [
                    "server1",
                    "site-1",
                    "site-2"
                ]

        Args:
            cc_issuers_conf: configuration of the CC token issuers.
                Each item in the list is a dict that contains the CC token issuer component ID,
                and the token expiration time in seconds.
            cc_verifier_ids: CC token verifiers component IDs
            verify_frequency: CC tokens verification frequency
            cc_enabled_sites: list of sites that are enabled for CC
            get_site_request_timeout: timeout value for get site request
            get_token_request_timeout: timeout value for get token request
            registration_token_timeout: total generation budget for registration (retry-capable issuers)
            refresh_token_timeout: periodic generation budget; None uses min(30, get_token_request_timeout / 2)
            required_site_verifier_ids: locally provisioned site-to-required-verifier IDs. When omitted,
                retain the strict all-verifier requirement; reprovision heterogeneous deployments to supply it.
            require_site_binding: refuse verifiers that do not explicitly support authenticated site binding.
        """
        FLComponent.__init__(self)
        self.site_name = None
        self.cc_issuers_conf = cc_issuers_conf
        self.cc_verifier_ids = cc_verifier_ids
        self.cc_enabled_sites = cc_enabled_sites
        self.required_site_verifier_ids = required_site_verifier_ids
        self.required_site_namespaces = None
        if type(require_site_binding) is not bool:
            raise ValueError("require_site_binding must be a boolean")
        self.require_site_binding = require_site_binding
        if required_site_verifier_ids is not None:
            if not isinstance(required_site_verifier_ids, dict) or set(required_site_verifier_ids) != set(
                cc_enabled_sites
            ):
                raise ValueError("required_site_verifier_ids must cover exactly cc_enabled_sites")
            for site, ids in required_site_verifier_ids.items():
                if (
                    not isinstance(site, str)
                    or not site
                    or not isinstance(ids, list)
                    or not ids
                    or any(not isinstance(v, str) or not v for v in ids)
                    or len(set(ids)) != len(ids)
                    or not set(ids).issubset(cc_verifier_ids)
                ):
                    raise ValueError(f"Invalid required_site_verifier_ids for {site}")

        if not isinstance(verify_frequency, int):
            raise ValueError(f"verify_frequency must be int, but got {type(verify_frequency).__name__}")

        self.verify_time = None
        self.cc_issuers = {}
        self.cc_verifiers = {}

        self.get_site_request_timeout = get_site_request_timeout
        timeouts = resolve_token_timeouts(registration_token_timeout, refresh_token_timeout, get_token_request_timeout)
        self.get_token_request_timeout = timeouts["get_token_request_timeout"]
        self.registration_token_timeout = timeouts["registration_token_timeout"]
        self.refresh_token_timeout = timeouts["refresh_token_timeout"]

        # Store engine reference for cell handlers
        self.engine = None

        self.lock = threading.RLock()

        # Cross-site validation support
        self.cross_validation_run_once = False
        self.cross_validation_thread = None
        self.cross_validation_interval = int(verify_frequency)
        self.cross_validation_stop_event = threading.Event()
        # A local startup bound; an orchestration deadline may be stricter.
        self._startup_deadline = None
        self._initial_membership_validated = False
        self._validation_failed = False

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == EventType.SYSTEM_BOOTSTRAP:
            try:
                self._setup_cc_authorizers(fl_ctx)
                self.site_name = fl_ctx.get_identity_name()
                self.engine = fl_ctx.get_engine()
                self.logger.info(f"Initialized CCManager for site: {self.site_name}")
            except Exception as e:
                err = f"Exception in attestation preparation: {e}"
                self.logger.error(err)
                self._shutdown_system(err, fl_ctx)
        elif event_type == EventType.BEFORE_CLIENT_REGISTER:
            # Client side: prepare CC tokens for registration
            self._generate_and_attach_tokens(fl_ctx)
        elif event_type == EventType.AFTER_CLIENT_REGISTER:
            # Client side: validate server's CC token
            verdict = self._registration_verdict(FQCN.ROOT_SERVER, fl_ctx.get_prop(CC_INFO))
            if verdict.error:
                self._shutdown_system(f"CC info validation failed: {verdict.error}", fl_ctx)
        elif event_type == EventType.CLIENT_REGISTER_RECEIVED:
            # Server side: validate client's token and prepare server's token
            # Skip CC processing for admin clients
            client_type = fl_ctx.get_prop(FLContextKey.CLIENT_TYPE)
            if client_type == ClientType.ADMIN:
                self.logger.info(f"Skipping CC validation for admin client (type={client_type})")
                return

            self.logger.info(f"Processing CC validation for client (type={client_type})")

            peer = fl_ctx.get_peer_context()
            client_name = fl_ctx.get_prop(FLContextKey.CLIENT_NAME)
            verdict = self._registration_verdict(client_name, peer.get_prop(CC_INFO) if peer else None)
            if verdict.error:
                raise NotAuthenticated(f"CC info validation failed: {verdict.error}")
            try:
                self._generate_and_attach_tokens(fl_ctx)
            except Exception as exc:
                self.logger.warning(f"CC token generation raised {type(exc).__name__} for site {client_name}")
                raise NotAuthenticated("CC token generation failed during registration") from None
        elif event_type == EventType.BEFORE_CHECK_CLIENT_RESOURCES:
            # Server side: job scheduler check client resources
            # Perform cross-site validation before scheduling jobs
            with self.lock:
                if not self._validation_failed and not self.cross_validation_run_once:
                    if self._perform_cross_site_validation(fl_ctx):
                        self.cross_validation_run_once = True
                    else:
                        self._validation_failed = True
                if self._validation_failed:
                    fl_ctx.set_prop(
                        key=FLContextKey.JOB_BLOCK_REASON,
                        value="CC participant validation failed",
                        sticky=False,
                        private=True,
                    )
        elif event_type == EventType.AFTER_CHECK_CLIENT_RESOURCES:
            client_resource_result = fl_ctx.get_prop(FLContextKey.RESOURCE_CHECK_RESULT)
            if client_resource_result:
                for site_name, check_result in client_resource_result.items():
                    is_resource_enough, reason = check_result
                    if not is_resource_enough and reason.startswith(CC_VERIFY_ERROR):
                        self.logger.error(f"Client resource check failed: {reason}")
                        self._shutdown_system(reason, fl_ctx)
                        break
        elif event_type == EventType.SUBMIT_JOB:
            job_meta = fl_ctx.get_prop(FLContextKey.JOB_META, {})
            byoc = job_meta.get(AppValidationKey.BYOC, False)
            if byoc:
                fl_ctx.set_prop(
                    key=FLContextKey.JOB_BLOCK_REASON, value="BYOC job not allowed for CC", sticky=False, private=True
                )
        elif event_type == EventType.SYSTEM_START:
            # Register CC validation channel handlers and start validation
            self._register_cc_handlers(fl_ctx)
            self._start_cross_site_validation(fl_ctx)
        elif event_type == EventType.SYSTEM_END:
            # Stop cross-site validation
            self._stop_cross_site_validation()

    def _setup_cc_authorizers(self, fl_ctx):
        engine = fl_ctx.get_engine()
        for conf in self.cc_issuers_conf:
            issuer_id = conf.get(CC_ISSUER_ID)
            expiration = conf.get(TOKEN_EXPIRATION)
            issuer = engine.get_component(issuer_id)
            if not isinstance(issuer, CCAuthorizer):
                raise RuntimeError(f"cc_issuer_id {issuer_id} must be a CCAuthorizer, but got {type(issuer).__name__}")
            self.cc_issuers[issuer] = expiration

        verifier_namespaces = {}
        for v_id in self.cc_verifier_ids:
            verifier = engine.get_component(v_id)
            if not isinstance(verifier, CCAuthorizer):
                raise RuntimeError(f"cc_verifier_id {v_id} must be a CCAuthorizer, but got {type(verifier).__name__}")
            if self.require_site_binding and (
                verifier.supports_site_binding is not True
                or type(verifier).verify_for_site is CCAuthorizer.verify_for_site
            ):
                raise RuntimeError(f"Verifier {v_id} does not support required site binding")
            namespace = verifier.get_namespace()
            if not isinstance(namespace, str) or not namespace:
                raise RuntimeError(f"Invalid namespace for verifier {v_id}")
            if namespace in self.cc_verifiers.keys():
                raise RuntimeError(f"Authorizer with namespace: {namespace} already exist.")
            self.cc_verifiers[namespace] = verifier
            verifier_namespaces[v_id] = namespace

        if self.required_site_verifier_ids is not None:
            self.required_site_namespaces = {
                site: {verifier_namespaces[v_id] for v_id in ids}
                for site, ids in self.required_site_verifier_ids.items()
            }

    def _generate_and_attach_tokens(self, fl_ctx: FLContext):
        """Generate and attach CC tokens for sending to peer."""
        cc_infos = self._generate_fresh_tokens_for_validation(timeout=self.registration_token_timeout)
        # A registration event's context can carry the peer identity.  Bind the
        # envelope to the local identity captured during SYSTEM_BOOTSTRAP so a
        # server reply cannot accidentally be labelled as the registering
        # client.
        fl_ctx.set_prop(key=CC_INFO, value={self.site_name: cc_infos}, sticky=False, private=False)
        self.logger.info("Prepared CC tokens for peer")

    def _registration_verdict(self, site, envelope):
        """Check the authenticated registration envelope; no failure policy here."""
        if not isinstance(site, str) or not site:
            return VerificationResult({}, ["missing registration identity"])
        if site not in self.cc_enabled_sites:
            return VerificationResult({}, [])
        if not isinstance(envelope, dict) or set(envelope) != {site}:
            return VerificationResult({}, ["CC info must name exactly the authenticated participant"])
        return self._verify_participants_tokens(envelope)

    def _check_namespaces(self, site, cc_info):
        if not isinstance(cc_info, list) or not cc_info:
            return False
        namespaces = [v.get(CC_NAMESPACE) for v in cc_info if isinstance(v, dict)]
        if self.required_site_verifier_ids is not None:
            expected = (self.required_site_namespaces or {}).get(site)
        else:
            expected = set(self.cc_verifiers)
        return (
            bool(expected)
            and len(namespaces) == len(cc_info)
            and all(isinstance(n, str) for n in namespaces)
            and len(set(namespaces)) == len(namespaces)
            and set(namespaces) == expected
        )

    def _verify_participants_tokens(self, participants_tokens: dict[str, list[dict[str, str]]]) -> VerificationResult:
        """Return a verdict, without deciding whether to reject or shut down.

        Authorizers may consume replay IDs. Provider exceptions are logged by
        type only and returned as failed verification.
        """
        result, errors = {}, []
        for site, cc_info in participants_tokens.items():
            if site not in self.cc_enabled_sites:
                result[site] = True
                continue
            if not self._check_namespaces(site, cc_info):
                errors.append(site + " namespace: {missing, duplicate or unexpected}")
                continue
            for info in cc_info:
                namespace = info[CC_NAMESPACE]
                verifier = self.cc_verifiers.get(namespace)
                try:
                    valid = verifier is not None and verifier.verify_for_site(info.get(CC_TOKEN, ""), site)
                except Exception as exc:
                    # Provider exception messages can contain tokens or evidence.
                    self.logger.warning("CC verifier %s raised %s for site %s", namespace, type(exc).__name__, site)
                    valid = False
                if valid:
                    result[site + "." + namespace] = True
                else:
                    errors.append(site + " namespace: {" + namespace + "}")
        return VerificationResult(result, errors)

    def _perform_cross_site_validation(self, fl_ctx: FLContext) -> bool:
        """Perform cross-site validation and shutdown system on failure.

        Returns:
            True if validation passed, False if validation failed (system will shutdown)
        """
        try:
            self.logger.info("Performing cross-site validation")

            # Collect fresh tokens from all sites
            all_tokens = self._collect_all_site_tokens(fl_ctx)

            if not all_tokens:
                self.logger.error("No tokens collected for validation")
                self._shutdown_system("No tokens collected for validation", fl_ctx)
                return False

            missing = set(self.cc_enabled_sites) - set(all_tokens)
            if missing:
                raise RuntimeError(f"Missing required CC participants: {sorted(missing)}")

            # Validate all tokens
            err = self._verify_participants_tokens(all_tokens).error
            if err:
                self.logger.error(f"Cross-site validation failed: {err}")
                self._shutdown_system(f"Cross-site validation failed: {err}", fl_ctx)
                return False
            else:
                self.logger.info("Cross-site validation passed")
                self._initial_membership_validated = True
                return True

        except Exception as e:
            self.logger.exception(f"Exception in cross-site validation: {e}")
            self._shutdown_system(f"Exception in cross-site validation: {e}", fl_ctx)
            return False

    def _get_all_sites(self) -> list[Tuple[str, str]]:
        """Get list of all sites (server + participating clients), excluding admin clients."""
        if not isinstance(self.engine, ServerEngineSpec):
            raise RuntimeError("_get_all_sites should only be called by server")
        all_sites = []
        if self.site_name in self.cc_enabled_sites:
            all_sites.append((FQCN.ROOT_SERVER, self.site_name))
        clients = self.engine.get_clients()
        if clients:
            for client in clients:
                # Filter out admin clients
                if not is_valid_admin_client_name(client.name) and client.name in self.cc_enabled_sites:
                    all_sites.append((client.get_fqcn(), client.name))
        self.logger.info(f"Server: Found {len(all_sites)} sites (excluding admin clients): {all_sites}")
        return all_sites

    def _get_all_cc_enabled_sites(self, fl_ctx: FLContext) -> list[Tuple[str, str]]:
        """Get list of all sites (server + participating clients), excluding admin clients.

        This method works differently depending on the context:
        - Server (ServerEngine): Gets all registered clients via engine.get_clients()
        - Client (ClientEngine): Dynamically requests current site list from server

        Admin clients are excluded from CC verification as they don't participate in FL jobs.

        Args:
            fl_ctx: FLContext

        Returns:
            List of tuples of (site fqcn, site name) (excluding admin clients).
        """
        engine = fl_ctx.get_engine()

        # Check if this is server engine
        if isinstance(engine, ServerEngineSpec):
            return self._get_all_sites()
        else:
            # Client side: dynamically request current site list from server
            all_sites = self._request_sites_from_server(fl_ctx)
            if all_sites:
                self.logger.info(f"Client: Received {len(all_sites)} sites from server: {all_sites}")
                return all_sites
            else:
                msg = "Client: Failed to get sites from server, using self only"
                self.logger.warning(msg)
                raise RuntimeError(msg)

    def _request_sites_from_server(
        self, fl_ctx: FLContext, timeout=None, strict_response=False
    ) -> list[Tuple[str, str]]:
        """Client side: Request current list of participating sites from server."""
        engine = fl_ctx.get_engine()
        cell = engine.get_cell()

        if not cell:
            self.logger.error("Cell not available")
            if strict_response:
                raise RuntimeError("Cell not available for CC participant discovery")
            return []

        try:
            request_message = new_cell_message({}, {"requester": self.site_name})

            response = cell.send_request(
                target=FQCN.ROOT_SERVER,
                channel=CC_CHANNEL,
                topic=CC_TOPIC_GET_SITES,
                request=request_message,
                timeout=self.get_site_request_timeout if timeout is None else timeout,
                optional=True,
            )

            if response:
                return_code = response.get_header(MessageHeaderKey.RETURN_CODE)
                if return_code == F3ReturnCode.OK:
                    payload = response.payload
                    if isinstance(payload, dict):
                        sites = payload.get("sites")
                        if (sites or strict_response) and isinstance(sites, list):
                            return sites

            if strict_response:
                raise RuntimeError("Invalid CC participant discovery response")
            return []

        except Exception as e:
            self.logger.exception(f"Error requesting sites from server: {e}")
            if strict_response:
                raise
            return []

    def _start_cross_site_validation(self, fl_ctx: FLContext):
        """Start periodic cross-site validation thread on ALL sites."""
        if self.cross_validation_thread is not None and self.cross_validation_thread.is_alive():
            self.logger.info("Cross-site validation already running")
            return

        self.cross_validation_stop_event.clear()
        if self._startup_deadline is None:
            self._startup_deadline = time.monotonic() + _CC_STARTUP_GRACE_SECONDS

        self.cross_validation_thread = threading.Thread(
            target=self._cross_site_validation_loop, args=[fl_ctx], daemon=True, name="CCManager-CrossSiteValidation"
        )
        self.cross_validation_thread.start()
        self.logger.info(f"Started cross-site validation with interval {self.cross_validation_interval}s")

    def _stop_cross_site_validation(self):
        """Stop cross-site validation thread."""
        self.cross_validation_stop_event.set()
        if self.cross_validation_thread is not None:
            self.logger.info("Stopping cross-site validation")
            self.cross_validation_thread.join(timeout=5.0)
            self.cross_validation_thread = None
            self.logger.info("Cross-site validation stopped")

    def _check_required_participant_discovery(self, all_sites):
        # Discovery supplies routes, never the attestation requirement. In
        # particular, a server must not remove itself or another required peer.
        if not isinstance(all_sites, list) or any(
            not isinstance(site, (list, tuple))
            or len(site) != 2
            or any(not isinstance(value, str) or not value for value in site)
            for site in all_sites
        ):
            raise RuntimeError("Invalid CC participant discovery response")
        names = [name for _, name in all_sites]
        routes = [fqcn for fqcn, _ in all_sites]
        if len(set(names)) != len(names) or len(set(routes)) != len(routes):
            raise RuntimeError("Duplicate CC participant names or routes")
        if any((name == FQCN.ROOT_SERVER) != (fqcn == FQCN.ROOT_SERVER) for fqcn, name in all_sites):
            raise RuntimeError("CC root-server route/identity mismatch")
        missing = set(self.cc_enabled_sites) - {self.site_name} - set(names)
        if missing:
            raise _RequiredCCParticipantsMissing(f"Missing required CC participants: {sorted(missing)}")

    def _startup_membership_pending(self, fl_ctx):
        """Wait only for absent registration, never for bad proofs or failed services."""
        if self._initial_membership_validated:
            return False
        remaining = self._startup_deadline - time.monotonic()
        if remaining <= 0:
            return False
        engine = fl_ctx.get_engine()
        if isinstance(engine, ServerEngineSpec):
            all_sites = self._get_all_sites()
        else:
            all_sites = self._request_sites_from_server(
                fl_ctx, timeout=min(self.get_site_request_timeout, remaining), strict_response=True
            )
        try:
            self._check_required_participant_discovery(all_sites)
        except _RequiredCCParticipantsMissing:
            if time.monotonic() >= self._startup_deadline:
                raise
            return True
        return False

    def _cross_site_validation_loop(self, fl_ctx: FLContext):
        """Periodic cross-site validation - runs on ALL sites."""
        # Keep a reference to the current thread
        my_thread = threading.current_thread()
        stop_event = self.cross_validation_stop_event

        # Pre-job validation stays immediate. Periodic discovery may wait for
        # required registration during the bounded initial membership phase.
        if self._startup_deadline is None:
            self._startup_deadline = time.monotonic() + _CC_STARTUP_GRACE_SECONDS
        jitter = random.uniform(0, self.cross_validation_interval * 0.2)
        initial_delay = self.cross_validation_interval + jitter
        if not self._initial_membership_validated:
            initial_delay = min(initial_delay, max(0, self._startup_deadline - time.monotonic()))
        self.logger.info(f"First periodic cross-site validation in {initial_delay:.1f}s")
        if stop_event.wait(timeout=initial_delay):
            self.logger.info("Cross-site validation stopped before first run")
            return

        while not stop_event.is_set() and self.cross_validation_thread is my_thread:
            # Use lock to prevent concurrent validation on the same site
            acquired = self.lock.acquire(blocking=False)
            if not acquired:
                self.logger.warning("Cross-site validation already in progress, skipping this cycle")
            else:
                try:
                    try:
                        waiting = self._startup_membership_pending(fl_ctx)
                    except Exception as e:
                        self._shutdown_system(f"Exception in cross-site validation: {e}", fl_ctx)
                        return
                    if waiting:
                        self.logger.info("Waiting for required CC participant registration")
                    else:
                        self.logger.info(f"Site {self.site_name} triggering periodic cross-site validation")
                        if self._perform_cross_site_validation(fl_ctx):
                            self.cross_validation_run_once = True
                        else:
                            return
                finally:
                    self.lock.release()
            # A pending membership wait cannot extend the startup deadline.
            wait = self.cross_validation_interval
            if not self._initial_membership_validated:
                wait = min(wait, max(0, self._startup_deadline - time.monotonic()))
            if not acquired and wait <= 0:
                # The deadline still expires, but a concurrent validator must
                # release the lock before we can make the strict attempt.
                wait = 1.0
            if stop_event.wait(timeout=wait):
                self.logger.info("Cross-site validation stopped")
                break

    def _collect_all_site_tokens(self, fl_ctx: FLContext) -> dict[str, list[dict[str, str]]]:
        """Collect FRESH CC tokens from all participants using dedicated CC channel.

        This method:
        1. Requests fresh tokens from ALL other sites
        2. Returns all fresh tokens for validation

        This ensures all tokens are freshly generated and synchronized.
        """
        all_tokens = {}
        engine = fl_ctx.get_engine()
        cell = engine.get_cell()

        if cell is None:
            self.logger.error("Cell is not available, cannot collect tokens via CC channel")
            return {}

        # Step 1: Generate this site's token first
        all_tokens[self.site_name] = self._generate_fresh_tokens_for_validation()
        self.logger.info(f"Generated fresh token for this site: {self.site_name}")

        # Step 2: Get list of all sites (exclude self)
        all_sites = self._get_all_cc_enabled_sites(fl_ctx)
        self._check_required_participant_discovery(all_sites)
        # use FQCN
        other_sites = [
            (fqcn, name) for fqcn, name in all_sites if name != self.site_name and name in self.cc_enabled_sites
        ]

        if not other_sites:
            self.logger.info("No other sites for validation, only this site")
            return all_tokens

        # Step 3: Request fresh tokens from all other known sites
        failed_sites = []
        self.logger.info(f"Requesting fresh tokens from {len(other_sites)} other sites: {other_sites}")

        # Send requests to all other sites
        request_message = new_cell_message({}, {"requester": self.site_name})

        for target_site, expected_name in other_sites:
            try:
                response = cell.send_request(
                    target=target_site,
                    channel=CC_CHANNEL,
                    topic=CC_TOPIC_REQUEST_TOKEN,
                    request=request_message,
                    timeout=self.get_token_request_timeout,
                    optional=True,
                )

                if response:
                    return_code = response.get_header(MessageHeaderKey.RETURN_CODE)
                    if return_code == F3ReturnCode.OK:
                        payload = response.payload
                        if isinstance(payload, dict):
                            site_name = payload.get("site_name")
                            cc_info = payload.get("cc_info")
                            if site_name == expected_name and cc_info:
                                all_tokens[site_name] = cc_info
                                self.logger.info(f"Received fresh token from site {site_name}")
                            else:
                                self.logger.warning(f"Invalid CC payload from {target_site}")
                                failed_sites.append(target_site)
                        else:
                            self.logger.warning(f"Invalid response type from {target_site}: {type(payload)}")
                            failed_sites.append(target_site)
                    else:
                        error_msg = response.get_header(MessageHeaderKey.ERROR, "unknown error")
                        self.logger.error(f"Failed to get token from {target_site}: {error_msg}")
                        failed_sites.append(target_site)
                else:
                    self.logger.warning(f"No response from site {target_site}")
                    failed_sites.append(target_site)

            except Exception as e:
                self.logger.exception(f"Error requesting token from {target_site}: {e}")
                failed_sites.append(target_site)

        if failed_sites:
            raise RuntimeError(f"Failed to collect tokens from sites: {failed_sites}")

        self.logger.info(f"Collected fresh tokens from {len(all_tokens)} sites: {list(all_tokens.keys())}")
        return all_tokens

    def _register_cc_handlers(self, fl_ctx: FLContext):
        """Register handlers for dedicated CC validation channel."""
        engine = fl_ctx.get_engine()
        cell = engine.get_cell()

        if cell is None:
            self.logger.warning("Cell is not available, cannot register CC validation handlers")
            return

        # Register handler for token refresh requests
        cell.register_request_cb(
            channel=CC_CHANNEL, topic=CC_TOPIC_REQUEST_TOKEN, cb=self._handle_token_refresh_request
        )

        # Server-only: Register handler for site list requests
        if isinstance(engine, ServerEngineSpec):
            cell.register_request_cb(channel=CC_CHANNEL, topic=CC_TOPIC_GET_SITES, cb=self._handle_get_sites_request)
            self.logger.info(f"Registered server CC handlers on channel '{CC_CHANNEL}'")
        else:
            self.logger.info(f"Registered client CC handlers on channel '{CC_CHANNEL}'")

    def _generate_fresh_tokens_for_validation(self, timeout=None) -> list[dict[str, str]]:
        """Generate completely fresh tokens for validation request.

        This creates NEW tokens on-the-fly for each validation request.

        Returns:
            List of fresh CC tokens ready for validation.
            Each token is a dict consists of CC_TOKEN, CC_NAMESPACE and CC_TOKEN_VALIDATED.
        """
        fresh_tokens = []
        deadline = time.monotonic() + (self.refresh_token_timeout if timeout is None else timeout)

        for issuer, expiration in self.cc_issuers.items():
            try:
                # Generate a brand new token for this specific request
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.cross_validation_stop_event.is_set():
                    raise CCTokenGenerateError("Token generation deadline exhausted or cancelled")
                new_token = issuer.generate_with_retry(remaining, self.cross_validation_stop_event)
                namespace = issuer.get_namespace()

                if not new_token:
                    self.logger.error(f"Failed to generate token for namespace {namespace}")
                    continue

                fresh_tokens.append({CC_TOKEN: new_token, CC_NAMESPACE: namespace, CC_TOKEN_VALIDATED: False})

                self.logger.info(f"Generated fresh token for validation: namespace={namespace}")

            except CCTokenGenerateError as e:
                self.logger.error(f"Error generating token: {e}")
                # Continue with other issuers even if one fails
                continue

        return fresh_tokens

    def _handle_token_refresh_request(self, request):
        """Handle request from another site to generate and return fresh token.

        This is called when another site initiates cross-site validation.

        IMPORTANT: Multiple validation events can happen simultaneously, so we generate
        a FRESH token for EACH request. CoCo proof IDs prevent reuse only within
        one verifier process and lifetime; this is not verifier-challenge freshness.
        """
        try:
            # Extract requester from payload
            payload = request.payload if hasattr(request, "payload") else {}
            requester = payload.get("requester", "unknown") if isinstance(payload, dict) else "unknown"
            self.logger.info(f"Received token refresh request from {requester}")

            cc_info = self._generate_fresh_tokens_for_validation()

            if not cc_info:
                self.logger.error("Failed to generate any tokens for validation request")
                return make_reply(F3ReturnCode.PROCESS_EXCEPTION, "Failed to generate tokens", None)

            # Return fresh tokens
            payload = {"site_name": self.site_name, "cc_info": cc_info}

            self.logger.info(f"Sending {len(cc_info)} fresh CC token(s) from site {self.site_name} to {requester}")
            return make_reply(F3ReturnCode.OK, "", payload)

        except Exception as e:
            self.logger.exception(f"Error handling token refresh request: {e}")
            return make_reply(F3ReturnCode.PROCESS_EXCEPTION, f"Failed to generate token: {str(e)}", None)

    def _handle_get_sites_request(self, request):
        """Server side: Handle request for current list of participating sites."""
        try:
            payload = request.payload if hasattr(request, "payload") else {}
            requester = payload.get("requester", "unknown") if isinstance(payload, dict) else "unknown"
            self.logger.info(f"Received sites list request from {requester}")

            all_sites = self._get_all_sites()

            # Return sites list
            response_payload = {"sites": all_sites}

            self.logger.info(f"Sending {len(all_sites)} sites to {requester}: {all_sites}")
            return make_reply(F3ReturnCode.OK, "", response_payload)

        except Exception as e:
            self.logger.exception(f"Error handling get_sites request: {e}")
            return make_reply(F3ReturnCode.PROCESS_EXCEPTION, f"Failed to get sites: {str(e)}", None)

    def _shutdown_system(self, reason: str, fl_ctx: FLContext):
        """Shuts down the entire NVFlare system due to CC validation failure."""
        self._validation_failed = True
        self.logger.critical(f"Shutting down site {self.site_name} due to: {reason}")
        engine = fl_ctx.get_engine()

        # Check if this is server or client
        if isinstance(engine, ServerEngineSpec):
            # Server side
            try:
                run_processes = engine.run_processes
                running_jobs = list(run_processes.keys())
                for job_id in running_jobs:
                    engine.job_runner.stop_run(job_id, fl_ctx)

                conn = Connection(app_ctx=engine, props={ConnProps.ADMIN_SERVER: engine.server.admin_server})
                cmd = TrainingCommandModule()
                args = ["shutdown", "all"]
                cmd.validate_command_targets(conn, args[1:])
                # Fail closed: the admin job check would refuse this shutdown while a job is
                # starting or finishing, and that refusal is only written to this connection.
                cmd.shutdown(conn, args, skip_job_check=True)

                self.logger.error(f"CC system shutdown initiated from server! Reason: {reason}")
            except Exception as e:
                self.logger.exception(f"Error during server shutdown: {e}")
                # Force exit as last resort
                sys.exit(1)
        else:
            # Client side - just exit
            self.logger.critical(f"CC validation failed on client! Shutting down. Reason: {reason}")
            os._exit(1)
