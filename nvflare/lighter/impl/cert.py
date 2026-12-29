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

import datetime
import json
import os
import re
from pathlib import Path

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization
from cryptography.x509.oid import NameOID

from nvflare.fuel.sec.cert_uri import job_ca_marker_uri
from nvflare.lighter.admin_cert_provider import get_admin_cert_provider_config
from nvflare.lighter.constants import CertFileBasename, CtxKey, ParticipantType, PropKey, ProvFileName
from nvflare.lighter.ctx import ProvisionContext
from nvflare.lighter.entity import Participant, Project
from nvflare.lighter.spec import Builder
from nvflare.lighter.utils import (
    Identity,
    bounded_validity,
    build_subject_alt_names,
    generate_cert,
    generate_keys,
    load_crt_bytes,
    serialize_cert,
    serialize_pri_key,
    write_pri_key_file,
    x509_name,
)

MAX_CN_LENGTH = 64
DEFAULT_CERT_VALID_DAYS = 360


def job_ca_subject(project_name: str) -> str:
    return f"job_ca.{project_name}"[:MAX_CN_LENGTH]


def build_job_ca_cert(
    project_name: str,
    issuer: x509.Name,
    signing_pri_key,
    subject_pub_key,
    not_valid_before: datetime.datetime,
    not_valid_after: datetime.datetime,
) -> x509.Certificate:
    """The job-signing intermediate CA: issues only leaf certs (pathlen:0) and carries the job-CA marker.

    The marker lets site-scope verification reject anything this CA issues by issuer, even a cert
    minted without the job URI by a stolen CA key.
    """
    return generate_cert(
        subject=Identity(job_ca_subject(project_name)),
        issuer=issuer,
        signing_pri_key=signing_pri_key,
        subject_pub_key=subject_pub_key,
        ca=True,
        ca_path_length=0,
        not_valid_before=not_valid_before,
        not_valid_after=not_valid_after,
        uri_names=[job_ca_marker_uri()],
    )


class _CertState:

    CERT_STATE_FILE = "cert.json"

    PROP_ROOT_CERT = CtxKey.ROOT_CERT
    PROP_ROOT_PRI_KEY = CtxKey.ROOT_PRI_KEY
    PROP_CERT = "cert"
    PROP_PRI_KEY = "pri_key"

    def __init__(self, state_dir: str):
        self.is_available = False
        self.state_dir = state_dir
        self.content = {}
        cert_file = os.path.join(state_dir, self.CERT_STATE_FILE)
        if os.path.exists(cert_file):
            self.is_available = True
            with open(cert_file, "rt") as f:
                self.content.update(json.load(f))

    def validate_root(self, root_cert: x509.Certificate):
        stored_root = self.get_root_cert()
        if stored_root and load_crt_bytes(stored_root.encode("ascii")) != root_cert:
            raise ValueError("The supplied root CA differs from the workspace root CA")

        # Older workspaces may have no stored root or may already contain mixed certificates.
        for subject, entry in self.content.items():
            if not isinstance(entry, dict) or self.PROP_CERT not in entry:
                continue
            cert = load_crt_bytes(entry[self.PROP_CERT].encode("ascii"))
            try:
                cert.verify_directly_issued_by(root_cert)
            except (InvalidSignature, ValueError) as e:
                raise ValueError(f"The supplied root CA did not issue the cached certificate for {subject}") from e

    def get_root_cert(self):
        return self.content.get(self.PROP_ROOT_CERT)

    def set_root_cert(self, cert):
        self.content[self.PROP_ROOT_CERT] = cert

    def get_root_pri_key(self):
        return self.content.get(self.PROP_ROOT_PRI_KEY)

    def set_root_pri_key(self, key):
        self.content[self.PROP_ROOT_PRI_KEY] = key

    def has_subject(self, subject: str):
        return subject in self.content

    def _add_subject_prop(self, subject: str, key: str, value):
        subject_data = self.content.get(subject)
        if not subject_data:
            subject_data = {}
            self.content[subject] = subject_data
        subject_data[key] = value

    def _get_subject_prop(self, subject: str, key: str):
        subject_data = self.content.get(subject)
        if not subject_data:
            return None
        return subject_data.get(key)

    def add_subject_cert(self, subject: str, cert):
        self._add_subject_prop(subject, self.PROP_CERT, cert)

    def get_subject_cert(self, subject: str):
        return self._get_subject_prop(subject, self.PROP_CERT)

    def add_subject_pri_key(self, subject: str, pri_key):
        self._add_subject_prop(subject, self.PROP_PRI_KEY, pri_key)

    def get_subject_pri_key(self, subject: str):
        return self._get_subject_prop(subject, self.PROP_PRI_KEY)

    def persist(self):
        cert_file = os.path.join(self.state_dir, self.CERT_STATE_FILE)
        tmp_file = cert_file + ".tmp"
        write_pri_key_file(tmp_file, json.dumps(self.content).encode())
        os.replace(tmp_file, cert_file)


class CertBuilder(Builder):
    def __init__(self, root_valid_days=DEFAULT_CERT_VALID_DAYS, enable_job_ca=True, public_root_cert=None):
        """Build certificate chain for every participant.

        Handles building (creating and self-signing) the root CA certificates, creating server, client and
        admin certificates, and having them signed by the root CA for secure communication. If the state folder has
        information about previously generated certs, it loads them back and reuses them.

        Args:
            root_valid_days: validity period in days for a newly generated root CA certificate. This value does not
                renew or replace a root CA already stored in the provisioning state.
            enable_job_ca: also generate a job-signing intermediate CA (job_ca.crt/job_ca.key) in the server
                startup kit. The server uses it at job deploy time to issue short-lived per-job certificates;
                without it, secure-mode jobs refuse to deploy. A server with external_job_ca skips generation
                independently of this setting and requires deployment-installed job-CA credentials.
            public_root_cert: path to an enterprise public root PEM file. Distribute this root and require
                externally managed credentials for all participants. Relative paths use the current directory
                for Python API callers; the CLI resolves them relative to project.yml.
        """
        if isinstance(root_valid_days, bool) or not isinstance(root_valid_days, int) or root_valid_days <= 0:
            raise ValueError(
                f"root_valid_days must be a positive integer, got {root_valid_days!r} "
                f"({type(root_valid_days).__name__})"
            )
        if not isinstance(enable_job_ca, bool):
            raise ValueError(f"enable_job_ca must be a bool, got {enable_job_ca!r} ({type(enable_job_ca).__name__})")

        if public_root_cert is not None and (not isinstance(public_root_cert, str) or not public_root_cert.strip()):
            raise ValueError("public_root_cert must be a non-empty certificate file path")
        self.public_root_cert = public_root_cert
        self.root_valid_days = root_valid_days
        self.enable_job_ca = enable_job_ca
        self.root_cert = None
        self.persistent_state = None
        self.serialized_cert = None
        self.pri_key = None
        self.pub_key = None
        self.subject = None
        self.issuer = None

    @staticmethod
    def _fix_server_name(server: Participant):
        """Server Name is used as CN of the cert. But the CN cannot exceed 63 chars. So we have to truncate it
        to make the cert.

        Server Name also serves as the identity of the server for all clients to verify, and it must match the
        CN in the server's cert.

        Server Name is also the default host name (unless default host is explicitly specified) for clients to
        connect to. Truncated name won't be a valid host name.

        We have to accommodate all these factors:

        - We truncate the server name and use it for both name and subject of the server. This will satisfy CN
        requirement of the cert, and will satisfy server identity validation by clients.

        - We check whether the DEFAULT_HOST property is explicitly specified in the server. If not, we explicitly
        set it to the original name.

        Args:
            server: the server to be fixed.

        Returns:

        """
        original_name = server.name
        if len(original_name) > MAX_CN_LENGTH:
            truncated_name = original_name[:MAX_CN_LENGTH]

            # both name and subject of the server must use the truncated name!
            server.name = truncated_name
            server.subject = truncated_name

            # also make the original_name the default host
            default_host = server.get_prop(PropKey.DEFAULT_HOST)
            if not default_host:
                # must use the original name as the default host
                server.set_prop(PropKey.DEFAULT_HOST, original_name)

    def initialize(self, project: Project, ctx: ProvisionContext):
        self._fix_server_name(project.get_server())
        if self.public_root_cert is not None:
            self._initialize_public_root(project)
            return

        state_dir = ctx.get_state_dir()
        self.persistent_state = _CertState(state_dir)
        state = self.persistent_state

        if project.root_private_key:
            # using project provided credentials
            self.serialized_cert = project.serialized_root_cert
            self.root_cert = x509.load_pem_x509_certificate(self.serialized_cert, default_backend())
            state.validate_root(self.root_cert)
            self.pri_key = project.root_private_key
            self.pub_key = self.pri_key.public_key()
            self.subject = self.root_cert.subject
            self.issuer = self.subject
            state.is_available = True
        elif state.is_available:
            state_root_cert = state.get_root_cert()
            self.serialized_cert = state_root_cert.encode("ascii")
            self.root_cert = x509.load_pem_x509_certificate(self.serialized_cert, default_backend())

            state_pri_key = state.get_root_pri_key()
            self.pri_key = serialization.load_pem_private_key(
                state_pri_key.encode("ascii"), password=None, backend=default_backend()
            )

            self.pub_key = self.pri_key.public_key()
            self.subject = self.root_cert.subject
            self.issuer = self.subject
            self._validate_existing_root_validity()

    def _initialize_public_root(self, project):
        if project.root_private_key or project.serialized_root_cert:
            raise ValueError("do not combine public-root-only provisioning with legacy project root/key arguments")
        for p in project.get_all_participants():
            if p.type == ParticipantType.ADMIN:
                if not get_admin_cert_provider_config(p) and p.get_prop(PropKey.EXTERNAL_CERT) is not True:
                    raise ValueError(
                        f"{p.name}: public-root-only provisioning requires admin_cert_provider or external_cert: true"
                    )
            elif p.type in (ParticipantType.SERVER, ParticipantType.CLIENT, ParticipantType.RELAY):
                if p.get_prop(PropKey.EXTERNAL_CERT) is not True:
                    raise ValueError(f"{p.name}: public-root-only provisioning requires external_cert: true")
            else:
                raise ValueError(f"public-root-only provisioning does not support participant type {p.type}")
            if p.type == ParticipantType.SERVER and p.get_prop(PropKey.EXTERNAL_JOB_CA) is not True:
                raise ValueError(f"{p.name}: public-root-only provisioning requires external_job_ca: true")
            if p.get_prop(PropKey.CC_ENABLED):
                raise ValueError("public-root-only provisioning cannot sign CC content")

        pem = Path(self.public_root_cert).read_bytes()
        remainder = re.sub(b"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", b"", pem, flags=re.DOTALL)
        if remainder.strip():
            raise ValueError(
                "public_root_cert must contain only PEM certificate data; remove annotations or private keys"
            )
        try:
            roots = x509.load_pem_x509_certificates(pem)
        except ValueError as ex:
            raise ValueError("public_root_cert is not a valid PEM certificate") from ex
        if len(roots) != 1:
            raise ValueError("public_root_cert must contain exactly one public trust root")
        root = roots[0]
        try:
            bc = root.extensions.get_extension_for_class(x509.BasicConstraints)
            ku = root.extensions.get_extension_for_class(x509.KeyUsage)
        except x509.ExtensionNotFound as ex:
            raise ValueError("public trust root requires CA BasicConstraints and KeyUsage with keyCertSign") from ex
        if not bc.critical or not bc.value.ca or not ku.value.key_cert_sign:
            raise ValueError("public trust root must be a CA with keyCertSign")
        if bc.value.path_length == 0:
            raise ValueError("public root path_length=0 cannot support the required subordinate job CA")
        try:
            root.verify_directly_issued_by(root)
        except (InvalidSignature, ValueError) as ex:
            raise ValueError("public trust root must have a valid self-signature") from ex
        if not root.not_valid_before_utc <= datetime.datetime.now(datetime.timezone.utc) < root.not_valid_after_utc:
            raise ValueError("public trust root is not currently valid")
        self.root_cert = root
        self.serialized_cert = serialize_cert(root)
        self.pri_key = None

    def _validate_existing_root_validity(self):
        actual_validity = self.root_cert.not_valid_after_utc - self.root_cert.not_valid_before_utc
        requested_validity = datetime.timedelta(days=self.root_valid_days)
        if actual_validity != requested_validity:
            actual_days = actual_validity.total_seconds() / datetime.timedelta(days=1).total_seconds()
            raise ValueError(
                f"root_valid_days={self.root_valid_days} does not match the existing root CA certificate's actual "
                f"validity of {actual_days:g} days (NotBefore {self.root_cert.not_valid_before_utc.isoformat()}, "
                f"NotAfter {self.root_cert.not_valid_after_utc.isoformat()}). root_valid_days only controls a newly "
                "generated root; use a new provisioning workspace or a root CA rollover procedure to change it."
            )

    def _build_root(self, subject, subject_org):
        assert isinstance(self.persistent_state, _CertState)
        if not self.persistent_state.is_available:
            pri_key, pub_key = generate_keys()
            self.issuer = x509_name(subject, subject_org)
            self.root_cert = self._generate_cert(
                subject,
                subject_org,
                self.issuer,
                pri_key,
                pub_key,
                valid_days=self.root_valid_days,
                ca=True,
            )
            self.pri_key = pri_key
            self.pub_key = pub_key
            self.serialized_cert = serialize_cert(self.root_cert)

            self.persistent_state.set_root_cert(self.serialized_cert.decode("ascii"))
            self.persistent_state.set_root_pri_key(serialize_pri_key(self.pri_key).decode("ascii"))

    def _build_write_cert_pair(self, participant: Participant, base_name, ctx: ProvisionContext):
        if participant.get_prop(PropKey.EXTERNAL_CERT):
            self._write_root_ca(participant, ctx)
            return

        assert isinstance(self.persistent_state, _CertState)
        subject = participant.subject
        if self.persistent_state.has_subject(subject):
            subject_cert = self.persistent_state.get_subject_cert(subject)
            cert = x509.load_pem_x509_certificate(subject_cert.encode("ascii"), default_backend())

            subject_pri_key = self.persistent_state.get_subject_pri_key(subject)
            pri_key = serialization.load_pem_private_key(
                subject_pri_key.encode("ascii"), password=None, backend=default_backend()
            )

            if participant.type == ParticipantType.SERVER:
                expected_names = build_subject_alt_names(
                    participant.get_default_host(), participant.get_prop(PropKey.HOST_NAMES), subject
                )
                try:
                    current_names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
                except x509.ExtensionNotFound:
                    current_names = ()
                if set(current_names) != set(expected_names):
                    cert = self._generate_participant_cert(participant, pri_key.public_key())
                    self.persistent_state.add_subject_cert(subject, serialize_cert(cert).decode("ascii"))

            if participant.type == ParticipantType.ADMIN:
                cn_list = cert.subject.get_attributes_for_oid(NameOID.UNSTRUCTURED_NAME)
                for cn in cn_list:
                    role = cn.value
                    new_role = participant.get_prop(PropKey.ROLE)
                    if role != new_role:
                        err_msg = (
                            f"{participant.name}'s previous role is {role} but is now {new_role}.\n"
                            + "Please delete existing workspace and provision from scratch."
                        )
                        raise RuntimeError(err_msg)
        else:
            pri_key, cert = self.get_pri_key_cert(participant)
            self.persistent_state.add_subject_cert(subject, serialize_cert(cert).decode("ascii"))
            self.persistent_state.add_subject_pri_key(subject, serialize_pri_key(pri_key).decode("ascii"))

        dest_dir = ctx.get_kit_dir(participant)
        with open(os.path.join(dest_dir, f"{base_name}.crt"), "wb") as f:
            f.write(serialize_cert(cert))
        write_pri_key_file(os.path.join(dest_dir, f"{base_name}.key"), serialize_pri_key(pri_key))

        if participant.type in [ParticipantType.CLIENT, ParticipantType.RELAY]:
            self._build_internal_listener_cert(participant, ctx)

        self._write_root_ca(participant, ctx)

    def _write_root_ca(self, participant: Participant, ctx: ProvisionContext):
        dest_dir = ctx.get_kit_dir(participant)
        with open(os.path.join(dest_dir, "rootCA.pem"), "wb") as f:
            f.write(self.serialized_cert)

    def _build_internal_listener_cert(self, participant: Participant, ctx: ProvisionContext):
        """Build server cert if the participant has internal listeners.
        Note that internal listener used to be only used for connecting SJ to SP, and CJ to SP, but now
        relay hierarchy is connected to internal listeners.

        Just like the FL Server, a relay could offer one or more hosts for other relays and clients to
        connect to. Therefore, the relay's server cert must include all these host names and IP addresses
        for others to make SSL-based connections using any one of these host names/addresses.

        Args:
            participant: the participant being provisioned
            ctx: a ProvisionContext object

        Returns: None

        """
        lh = participant.get_listening_host()
        if not lh:
            return

        dest_dir = ctx.get_kit_dir(participant)
        project = ctx.get_project()

        # make a fake/temp server participant to use the get_pri_key_cert() method!
        tmp_participant = Participant(
            type=ParticipantType.SERVER,
            name=participant.name,
            org=participant.org,
            project=project,
            props={
                PropKey.HOST_NAMES: lh.host_names,
                PropKey.DEFAULT_HOST: lh.default_host,
            },
        )
        tmp_pri_key, tmp_cert = self.get_pri_key_cert(tmp_participant)

        # The listener cert is a Server Cert.
        bn = CertFileBasename.SERVER
        with open(os.path.join(dest_dir, f"{bn}.crt"), "wb") as f:
            f.write(serialize_cert(tmp_cert))
        write_pri_key_file(os.path.join(dest_dir, f"{bn}.key"), serialize_pri_key(tmp_pri_key))

    def build(self, project: Project, ctx: ProvisionContext):
        if self.public_root_cert is not None:
            ctx[CtxKey.ROOT_CERT] = self.root_cert
            for participant in project.get_all_participants():
                self._write_root_ca(participant, ctx)
            return
        self._build_root(project.name, subject_org=None)
        ctx[CtxKey.ROOT_CERT] = self.root_cert
        ctx[CtxKey.ROOT_PRI_KEY] = self.pri_key
        ctx.info(
            f"Root CA validity: NotBefore={self.root_cert.not_valid_before_utc.isoformat()}, "
            f"NotAfter={self.root_cert.not_valid_after_utc.isoformat()}"
        )

        server = project.get_server()
        if server:
            self._build_write_cert_pair(server, CertFileBasename.SERVER, ctx)
            if self.enable_job_ca and not server.get_prop(PropKey.EXTERNAL_JOB_CA):
                self._build_write_job_ca(project, server, ctx)

        for client in project.get_clients():
            self._build_write_cert_pair(client, CertFileBasename.CLIENT, ctx)

        for relay in project.get_relays():
            self._build_write_cert_pair(relay, CertFileBasename.CLIENT, ctx)

        for admin in project.get_admins():
            if get_admin_cert_provider_config(admin):
                self._write_root_ca(admin, ctx)
            else:
                self._build_write_cert_pair(admin, CertFileBasename.CLIENT, ctx)

    def _build_write_job_ca(self, project: Project, server: Participant, ctx: ProvisionContext):
        """Generate the job-signing intermediate CA and write it to the server startup kit.

        The job CA is signed by the root, constrained to issue only leaf certs (pathlen:0), and its
        private key goes only to the server kit. The server uses it at job deploy time to issue
        short-lived per-job certificates that chain to the project root.
        """
        assert isinstance(self.persistent_state, _CertState)
        subject = job_ca_subject(project.name)
        cert_pem = None
        key_pem = None
        if self.persistent_state.has_subject(subject):
            stored_cert_pem = self.persistent_state.get_subject_cert(subject).encode("ascii")
            stored_cert = load_crt_bytes(stored_cert_pem)
            if stored_cert.not_valid_after_utc > datetime.datetime.now(datetime.timezone.utc):
                cert_pem = stored_cert_pem
                key_pem = self.persistent_state.get_subject_pri_key(subject).encode("ascii")
            else:
                ctx.info(f"stored job CA expired at {stored_cert.not_valid_after_utc.isoformat()}; regenerating")

        if cert_pem is None:
            pri_key, pub_key = generate_keys()
            now, not_valid_after = self._bounded_not_valid_after("job CA")
            cert = build_job_ca_cert(project.name, self.issuer, self.pri_key, pub_key, now, not_valid_after)
            cert_pem = serialize_cert(cert)
            key_pem = serialize_pri_key(pri_key)
            self.persistent_state.add_subject_cert(subject, cert_pem.decode("ascii"))
            self.persistent_state.add_subject_pri_key(subject, key_pem.decode("ascii"))

        dest_dir = ctx.get_kit_dir(server)
        with open(os.path.join(dest_dir, ProvFileName.JOB_CA_CERT), "wb") as f:
            f.write(cert_pem)
        write_pri_key_file(os.path.join(dest_dir, ProvFileName.JOB_CA_KEY), key_pem)

    def _bounded_not_valid_after(self, subject_desc: str):
        """Validity window for a cert signed by the root: now until DEFAULT_CERT_VALID_DAYS, clamped to the root."""
        try:
            return bounded_validity(self.root_cert, DEFAULT_CERT_VALID_DAYS)
        except ValueError as e:
            raise RuntimeError(f"cannot generate certificate for '{subject_desc}': root CA {e}") from e

    def get_pri_key_cert(self, participant: Participant):
        pri_key, pub_key = generate_keys()
        return pri_key, self._generate_participant_cert(participant, pub_key)

    def _generate_participant_cert(self, participant: Participant, pub_key):
        subject = participant.subject
        subject_org = participant.org
        if participant.type == ParticipantType.ADMIN:
            role = participant.get_prop(PropKey.ROLE)
        else:
            role = None

        now, not_valid_after = self._bounded_not_valid_after(participant.name)

        server = participant if participant.type == ParticipantType.SERVER else None
        return self._generate_cert(
            subject,
            subject_org,
            self.issuer,
            self.pri_key,
            pub_key,
            role=role,
            server=server,
            not_valid_before=now,
            not_valid_after=not_valid_after,
        )

    @staticmethod
    def _generate_cert(
        subject,
        subject_org,
        issuer,
        signing_pri_key,
        subject_pub_key,
        valid_days=DEFAULT_CERT_VALID_DAYS,
        ca=False,
        ca_path_length=None,
        role=None,
        server: Participant = None,
        server_default_host=None,
        server_additional_hosts=None,
        extra_extensions=None,
        not_valid_before=None,
        not_valid_after=None,
        uri_names=None,
    ):
        if server:
            # This is to generate a server cert.
            # Use SubjectAlternativeName for all host names
            server_default_host = server.get_default_host()
            server_additional_hosts = server.get_prop(PropKey.HOST_NAMES)

        return generate_cert(
            subject=Identity(subject, subject_org, role),
            issuer=issuer if isinstance(issuer, x509.Name) else Identity(issuer),
            signing_pri_key=signing_pri_key,
            subject_pub_key=subject_pub_key,
            valid_days=valid_days,
            ca=ca,
            ca_path_length=ca_path_length,
            server_default_host=server_default_host,
            server_additional_hosts=server_additional_hosts,
            extra_extensions=extra_extensions,
            not_valid_before=not_valid_before,
            not_valid_after=not_valid_after,
            uri_names=uri_names,
        )

    def finalize(self, project: Project, ctx: ProvisionContext):
        if self.public_root_cert is not None:
            return
        assert isinstance(self.persistent_state, _CertState)
        self.persistent_state.persist()
