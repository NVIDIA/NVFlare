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
from nvflare.fuel.f3.cellnet.defs import CellChannel, MessageHeaderKey
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.hci.base64_utils import b64str_to_str, str_to_b64str
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import InternalCommands, ReplyKeyword
from nvflare.fuel.hci.reg import CommandModule, CommandModuleSpec, CommandSpec
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.sec.admin_audit import record, reject, snapshot
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.fuel.utils.time_utils import time_to_string
from nvflare.private.fed.utils.identity_utils import IdentityAsserter, TokenVerifier
from nvflare.security.logging import secure_format_exception

LIST_SESSIONS_CMD_NAME = InternalCommands.LIST_SESSIONS
CHECK_SESSION_CMD_NAME = InternalCommands.CHECK_SESSION


class Session(object):
    def __init__(
        self,
        sess_id,
        user_name,
        org,
        role,
        origin_fqcn,
        active_study=DEFAULT_STUDY,
        cert_exp=None,
        cert_studies=(),
    ):
        """Object keeping track of an admin client session with token and time data."""
        self.sess_id = sess_id
        self.user_name = user_name
        self.user_org = org
        self.user_role = role
        self.active_study = active_study
        self.cert_exp = cert_exp
        self.cert_studies = tuple(cert_studies)
        self.origin_fqcn = origin_fqcn
        self.start_time = time.time()
        self.last_active_time = time.time()
        self.audit_reference = ""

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
        if self.cert_studies:
            user["cs"] = self.cert_studies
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
        cert_studies = user.get("cs", ())
        if not isinstance(cert_studies, (list, tuple)) or not all(isinstance(s, str) for s in cert_studies):
            raise ValueError("invalid certificate studies in session token")
        return Session(
            user_name=user.get("n"),
            role=user.get("r"),
            org=user.get("o"),
            sess_id=user.get("s"),
            origin_fqcn="",
            active_study=user.get("study", user.get("t", DEFAULT_STUDY)),
            cert_exp=user.get("ce"),
            cert_studies=cert_studies,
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
        self.downloads = {}  # session ID => {transaction ID: cancel callback}
        self.idle_timeout = idle_timeout
        self.monitor_interval = monitor_interval
        self.asked_to_stop = False
        self.monitor = threading.Thread(target=self.monitor_sessions)
        self.monitor.daemon = True
        self.monitor.start()

    def check_sessions(self):
        """End sessions whose idle or certificate budget has expired."""
        now = time.time()
        with self.sess_update_lock:
            sessions = list(self.sessions.values())

        for sess in sessions:
            if now - sess.last_active_time > self.idle_timeout or sess.is_cert_expired(now):
                self.end_session_by_id(
                    sess.sess_id,
                    "Your session is closed due to inactivity or cert expiry.",
                    audit_reason="certificate_expired" if sess.is_cert_expired(now) else "inactivity",
                )
                break

    def monitor_sessions(self):
        """Runs loop in a thread to end sessions that time out."""
        while not self.asked_to_stop:
            self.check_sessions()
            time.sleep(self.monitor_interval)

    def shutdown(self):
        self.asked_to_stop = True

    def create_session(
        self,
        user_name,
        user_org,
        user_role,
        origin_fqcn,
        active_study=DEFAULT_STUDY,
        cert_exp=None,
        cert_studies=(),
    ):
        """Creates new session with a new session token.

        Args:
            user_name: username for session
            user_org: org of the user
            user_role: user's role
            origin_fqcn: request origin FQCN
            active_study: study selected for the session
            cert_exp: admin certificate expiration time
            cert_studies: named studies authorized by the admin certificate

        Returns: Session

        """
        sess_id = str(uuid.uuid4())
        sess = Session(
            sess_id=sess_id,
            user_name=user_name,
            org=user_org,
            role=user_role,
            origin_fqcn=origin_fqcn,
            active_study=active_study,
            cert_exp=cert_exp,
            cert_studies=cert_studies,
        )
        with self.sess_update_lock:
            self.sessions[sess_id] = sess
        sess.audit_reference = record("admin.session.created", user=user_name, study=active_study)
        return sess

    def recreate_session(self, token: str, origin_fqcn, id_asserter: IdentityAsserter):
        sess = Session.decode_token(token, id_asserter)
        if not sess:
            raise ValueError("invalid session token")
        if sess.is_cert_expired():
            raise ValueError("admin certificate for session token is expired")
        sess.origin_fqcn = origin_fqcn
        with self.sess_update_lock:
            self.sessions[sess.sess_id] = sess
        sess.audit_reference = record("admin.session.restored", user=sess.user_name, study=sess.active_study)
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
        if stored_session and stored_session.is_cert_expired():
            self.end_session_by_id(
                stored_session.sess_id,
                "Your session is closed due to inactivity or cert expiry.",
                audit_reason="certificate_expired",
            )
            return None
        return stored_session

    def bind_download(self, sess_id: str, tx_id: str, cancel_cb: Callable[[], None]) -> bool:
        """Bind an authorized download transaction to its current session."""
        with self.sess_update_lock:
            sess = self.sessions.get(sess_id)
            if not sess or sess.is_cert_expired():
                return False
            self.downloads.setdefault(sess_id, {})[tx_id] = cancel_cb
        return True

    def mark_download_active(self, sess_id: str, tx_id: str) -> bool:
        """Refresh a session only for verified progress from one of its bound downloads."""
        with self.sess_update_lock:
            sess = self.sessions.get(sess_id)
            session_downloads = self.downloads.get(sess_id)
            if not sess or sess.is_cert_expired() or not session_downloads or tx_id not in session_downloads:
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

    def get_sessions(self):
        result = []
        with self.sess_update_lock:
            for _, s in self.sessions.items():
                result.append(s)
        return result

    def end_session_by_id(self, sess_id: str, reason=None, *, audit_reason="logout"):
        with self.sess_update_lock:
            sess = self.sessions.pop(sess_id, None)
            downloads = self.downloads.pop(sess_id, {})
        if sess:
            record(
                "admin.session.ended",
                user=sess.user_name,
                ref=snapshot().request_id or sess.audit_reference,
                reason=audit_reason,
                study=sess.active_study,
            )
        if sess and reason:
            try:
                self.cell.fire_and_forget(
                    channel=CellChannel.HCI,
                    topic="SESSION_EXPIRED",
                    targets=sess.origin_fqcn,
                    message=CellMessage(payload=reason),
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
                CommandSpec(
                    name=InternalCommands.SESSION_STATUS,
                    description="inspect the current session's expiry",
                    usage=InternalCommands.SESSION_STATUS,
                    handler_func=self.handle_session_status,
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
            reject("admin.session.rejected", user="unknown", reason="missing_token")
            conn.append_error("invalid_session")
            return

        hci = conn.get_prop(ConnProps.HCI_SERVER)
        id_asserter = hci.get_id_asserter() if hci else None
        sess = self.get_session(token, id_asserter)
        if sess:
            conn.append_string("OK")
        else:
            reject("admin.session.rejected", user="unknown", reason="invalid_or_expired_token")
            conn.append_error(ReplyKeyword.SESSION_INACTIVE)
            conn.append_string(
                "admin client session timed out after {} seconds of inactivity - logging out".format(self.idle_timeout)
            )

    def handle_session_status(self, conn: Connection, args: List[str]):
        token = conn.get_token()
        request = conn.get_prop(ConnProps.REQUEST)
        origin = request.get_header(MessageHeaderKey.ORIGIN) if isinstance(request, CellMessage) else None
        hci = conn.get_prop(ConnProps.HCI_SERVER)
        id_asserter = hci.get_id_asserter() if hci else None

        status = self._session_status(token, origin, id_asserter)
        if status is None:
            reject("admin.session.rejected", user="unknown", reason="invalid_or_unbound_token")
            conn.append_error(ReplyKeyword.SESSION_INACTIVE)
            return
        conn.append_dict(status)

    def _session_status(self, token, origin, id_asserter):
        if not token or not origin:
            return None
        try:
            verified = Session.decode_token(token, id_asserter)
        except Exception:
            return None
        if not verified:
            return None

        with self.sess_update_lock:
            session = self.sessions.get(verified.sess_id)
            if not session or session.origin_fqcn != origin:
                return None
            now = time.time()
            cert_exp = session.cert_exp
            last_active = session.last_active_time
            idle_exp = last_active + self.idle_timeout
            expired = session.is_cert_expired(now) or now - last_active > self.idle_timeout

        return {
            "state": "expired" if expired else "active",
            "certificate_expires_at": cert_exp,
            "idle_expires_at": idle_exp,
            "expires_at": idle_exp if cert_exp is None else min(cert_exp, idle_exp),
        }
