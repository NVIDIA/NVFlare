# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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
import json
import threading
import time
import uuid
from typing import Callable, List

from nvflare.apis.job_def import DEFAULT_STUDY
from nvflare.fuel.f3.cellnet.defs import CellChannel, MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.hci.base64_utils import b64str_to_str, str_to_b64str
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import InternalCommands, ReplyKeyword
from nvflare.fuel.hci.reg import CommandModule, CommandModuleSpec, CommandSpec
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.fuel.utils.time_utils import time_to_string
from nvflare.private.fed.utils.identity_utils import IdentityAsserter, TokenVerifier
from nvflare.security.logging import secure_format_exception
from nvflare.security.study_registry import StudyRegistryService

LIST_SESSIONS_CMD_NAME = InternalCommands.LIST_SESSIONS
CHECK_SESSION_CMD_NAME = InternalCommands.CHECK_SESSION


class Session(object):
    def __init__(
        self, sess_id, user_name, org, role, origin_fqcn, active_study=DEFAULT_STUDY, cert_exp=None, *, peer=None
    ):
        """Object keeping track of an admin client session with token and time data."""
        self.sess_id = sess_id
        self.user_name = user_name
        self.user_org = org
        self.user_role = role
        self.active_study = active_study
        self.cert_exp = cert_exp
        self.origin_fqcn = origin_fqcn
        self.peer = peer
        self.start_time = time.time()
        self.last_active_time = time.time()

    def mark_active(self):
        self.last_active_time = time.time()

    def is_cert_expired(self, now=None):
        if not self.cert_exp:
            return False
        now = time.time() if now is None else now
        return now >= self.cert_exp

    def make_token(self, id_asserter: IdentityAsserter):
        user = {
            "n": self.user_name,
            "r": self.user_role,
            "o": self.user_org,
            "s": self.sess_id,
            "study": self.active_study,
        }
        if self.cert_exp:
            user["ce"] = self.cert_exp
        ds = json.dumps(user)
        bds = str_to_b64str(ds)
        signature = id_asserter.sign(ds, return_str=True)

        # both bds and signature are b64 str
        return f"{bds}:{signature}"

    @staticmethod
    def decode_token(token: str, id_asserter: IdentityAsserter):
        if not isinstance(token, str):
            raise ValueError(f"token must be str but got {type(token)}")
        if not id_asserter:
            raise ValueError("cannot decode session token without an identity asserter")

        parts = token.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid token {token}: expects 2 parts but got {len(parts)}")

        bds = parts[0]
        signature = parts[1]
        ds = b64str_to_str(bds)
        token_verifier = TokenVerifier(id_asserter.cert)
        is_valid = token_verifier.verify("", ds, signature)
        if not is_valid:
            return None

        user = json.loads(ds)
        return Session(
            user_name=user.get("n"),
            role=user.get("r"),
            org=user.get("o"),
            sess_id=user.get("s"),
            origin_fqcn="",
            active_study=user.get("study", user.get("t", DEFAULT_STUDY)),
            cert_exp=user.get("ce"),
        )


class SessionManager(CommandModule):
    def __init__(self, cell, idle_timeout=1800, monitor_interval=5):
        """Session manager.

        Args:
            idle_timeout: session idle timeout
            monitor_interval: interval for obtaining updates when monitoring
        """
        if monitor_interval <= 0:
            monitor_interval = 5

        self.cell = cell
        self.logger = get_obj_logger(self)
        self.sess_update_lock = threading.Lock()
        self.sessions = {}  # token => Session
        self.uploads = {}  # session ID => {stream key: cancel callback}
        self.downloads = {}  # session ID => {transaction ID: cancel callback}
        self.idle_timeout = idle_timeout
        self.monitor_interval = monitor_interval
        self.asked_to_stop = False
        self.monitor = threading.Thread(target=self.monitor_sessions)
        self.monitor.daemon = True
        self.monitor.start()

    def check_sessions(self):
        """Close sessions whose idle, certificate, or study authorization has expired."""
        with self.sess_update_lock:
            sessions = list(self.sessions)
        for sess_id in sessions:
            self.end_session_by_id(sess_id, "Your session is closed.", expired_only=True)

    def monitor_sessions(self):
        while not self.asked_to_stop:
            self.check_sessions()
            time.sleep(self.monitor_interval)

    def shutdown(self):
        self.asked_to_stop = True

    def create_session(
        self, user_name, user_org, user_role, origin_fqcn, active_study=DEFAULT_STUDY, cert_exp=None, *, peer=None
    ):
        """Creates new session with a new session token.

        Args:
            user_name: username for session
            user_org: org of the user
            user_role: user's role
            origin_fqcn: request origin FQCN
            id_asserter: used to sign session token

        Returns: Session

        """
        sess_id = str(uuid.uuid4())
        sess = Session(
            sess_id=sess_id,
            user_name=user_name,
            org=user_org,
            role=user_role,
            origin_fqcn=origin_fqcn,
            peer=peer,
            active_study=active_study,
            cert_exp=cert_exp,
        )
        with self.sess_update_lock:
            self.sessions[sess_id] = sess
        return sess

    def get_session(self, token: str, id_asserter: IdentityAsserter):
        try:
            sess = Session.decode_token(token, id_asserter)
            if sess is None:
                return None
        except Exception:
            return None

        with self.sess_update_lock:
            stored_session = self.sessions.get(sess.sess_id)
        return stored_session

    def bind_download(self, sess_id: str, tx_id: str, cancel_cb: Callable[[], None]) -> bool:
        """Bind an authorized download transaction to its current session."""
        with self.sess_update_lock:
            sess = self.sessions.get(sess_id)
            if not sess or not self._is_active(sess, time.time()):
                return False
            self.downloads.setdefault(sess_id, {})[tx_id] = cancel_cb
        return True

    def mark_download_active(self, sess_id: str, tx_id: str) -> bool:
        """Refresh a session only for verified progress from one of its bound downloads."""
        with self.sess_update_lock:
            sess = self.sessions.get(sess_id)
            session_downloads = self.downloads.get(sess_id)
            if (
                not sess
                or not self._is_active(sess, time.time())
                or not session_downloads
                or tx_id not in session_downloads
            ):
                return False
            sess.mark_active()
        return True

    def end_download(self, sess_id: str, tx_id: str):
        with self.sess_update_lock:
            session_downloads = self.downloads.get(sess_id)
            if not session_downloads:
                return
            session_downloads.pop(tx_id, None)
            if not session_downloads:
                self.downloads.pop(sess_id, None)

    def _is_active(self, session, now):
        if now - session.last_active_time > self.idle_timeout or session.is_cert_expired(now):
            return False

        if session.active_study != DEFAULT_STUDY:
            registry = StudyRegistryService.get_registry()
            return bool(registry and registry.has_user(session.user_name, session.active_study))
        return True

    def validate_session(self, session, *, refresh=False):
        """Check current authorization and optionally record accepted activity."""
        with self.sess_update_lock:
            now = time.time()
            if self.sessions.get(session.sess_id) is not session or not self._is_active(session, now):
                return False
            if refresh:
                session.last_active_time = now
            return True

    def get_request_session(self, conn: Connection, *, refresh=False):
        """Find the live certificate-issued session bound to the receiving peer."""
        request = conn.get_prop(ConnProps.REQUEST)
        hci = conn.get_prop(ConnProps.HCI_SERVER)
        if hci is None:
            return None
        if isinstance(request, CellMessage):
            origin = request.get_header(MessageHeaderKey.ORIGIN)
            peer = request.get_prop(MessagePropKey.ADMIN_PEER)
        else:
            origin = conn.get_prop(ConnProps.UPLOAD_ORIGIN)
            peer = conn.get_prop(ConnProps.UPLOAD_PEER)
        id_asserter = hci.get_id_asserter()
        if not origin or peer is None or id_asserter is None:
            return None
        session = self.get_session(conn.get_token(), id_asserter)
        if session is not None and session.origin_fqcn == origin and session.peer is peer:
            if self.validate_session(session, refresh=refresh):
                return session
        return None

    def accept_upload_chunk(self, session, stream_key, cancel_cb):
        with self.sess_update_lock:
            now = time.time()
            if self.sessions.get(session.sess_id) is not session or not self._is_active(session, now):
                return False
            self.uploads.setdefault(session.sess_id, {}).setdefault(stream_key, cancel_cb)
            session.last_active_time = now
            return True

    def end_upload(self, session, stream_key):
        with self.sess_update_lock:
            uploads = self.uploads.get(session.sess_id)
            if uploads is not None:
                uploads.pop(stream_key, None)
                if not uploads:
                    self.uploads.pop(session.sess_id)

    def get_sessions(self):
        result = []
        with self.sess_update_lock:
            for _, s in self.sessions.items():
                result.append(s)
        return result

    def end_session_by_id(self, sess_id: str, reason=None, *, expired_only=False):
        with self.sess_update_lock:
            sess = self.sessions.get(sess_id)
            if not sess or (expired_only and self._is_active(sess, time.time())):
                return
            self.sessions.pop(sess_id)
            uploads = self.uploads.pop(sess_id, {})
            downloads = self.downloads.pop(sess_id, {})
        if sess and reason:
            try:
                message = CellMessage(payload=reason)
                message.set_prop(MessagePropKey.TARGET_ADMIN_PEER, sess.peer)
                self.cell.fire_and_forget(
                    channel=CellChannel.HCI,
                    topic="SESSION_EXPIRED",
                    targets=sess.origin_fqcn,
                    message=message,
                    optional=True,
                )
            except Exception as ex:
                self.logger.error(f"failed to notify expired session {sess_id}: {secure_format_exception(ex)}")
        for tx_id, cancel_cb in downloads.items():
            try:
                cancel_cb()
            except Exception as ex:
                self.logger.error(
                    f"failed to cancel download {tx_id} for session {sess_id}: {secure_format_exception(ex)}"
                )

        for cancel in uploads.values():
            try:
                cancel()
            except Exception as ex:
                self.logger.error(f"failed to cancel upload for session {sess_id}: {secure_format_exception(ex)}")

    def get_spec(self):
        return CommandModuleSpec(
            name="sess",
            cmd_specs=[
                CommandSpec(
                    name=LIST_SESSIONS_CMD_NAME,
                    description="list user sessions",
                    usage=LIST_SESSIONS_CMD_NAME,
                    handler_func=self.handle_list_sessions,
                    visible=False,
                    enabled=True,
                ),
                CommandSpec(
                    name=CHECK_SESSION_CMD_NAME,
                    description="check if session is active",
                    usage=CHECK_SESSION_CMD_NAME,
                    handler_func=self.handle_check_session,
                    visible=False,
                ),
            ],
        )

    def handle_list_sessions(self, conn: Connection, args: List[str]):
        """Lists sessions and the details in a table.

        Registered in the FedAdminServer with ``cmd_reg.register_module(sess_mgr)``.
        """
        with self.sess_update_lock:
            sess_list = list(self.sessions.values())
        sess_list.sort(key=lambda x: x.user_name, reverse=False)
        table = conn.append_table(["User", "Org", "Role", "Session ID", "Start", "Last Active", "Idle"])
        for s in sess_list:
            table.add_row(
                [
                    s.user_name,
                    s.user_org,
                    s.user_role,
                    s.sess_id,
                    time_to_string(s.start_time),
                    time_to_string(s.last_active_time),
                    f"{(time.time() - s.last_active_time)}",
                ]
            )

    def handle_check_session(self, conn: Connection, args: List[str]):
        token = conn.get_token()
        if not token:
            conn.append_error("invalid_session")
            return

        sess = self.get_request_session(conn)
        if sess:
            conn.append_string("OK")
        else:
            conn.append_error(ReplyKeyword.SESSION_INACTIVE)
            conn.append_string(
                "admin client session timed out after {} seconds of inactivity - logging out".format(self.idle_timeout)
            )
