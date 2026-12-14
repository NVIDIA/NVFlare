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

"""Create a disposable trust root, site issuer, and server and admin credentials."""

import sys
from pathlib import Path

from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID

from nvflare.fuel.sec.cert_uri import job_ca_marker_uri
from nvflare.lighter.utils import (
    Identity,
    generate_cert,
    generate_keys,
    serialize_cert,
    serialize_pri_key,
    write_pri_key_file,
)


def create_demo_pki(directory: Path):
    directory.mkdir(mode=0o700)
    root_key, root_pub = generate_keys()
    root_id = Identity("enrollment-demo-root")
    root = generate_cert(root_id, root_id, root_key, root_pub, ca=True, ca_path_length=1, valid_days=30)
    root_pem = serialize_cert(root)
    (directory / "rootCA.pem").write_bytes(root_pem)

    def issue(filename, subject, *, chain=b"", **profile):
        key, pub = generate_keys()
        cert = generate_cert(subject, root.subject, root_key, pub, valid_days=7, **profile)
        (directory / f"{filename}.crt").write_bytes(serialize_cert(cert) + chain)
        write_pri_key_file(directory / f"{filename}.key", serialize_pri_key(key))

    issue("issuer", Identity("site-enrollment-ca"), ca=True, ca_path_length=0, chain=root_pem)
    issue("job_ca", Identity("server-job-ca"), ca=True, ca_path_length=0, uri_names=[job_ca_marker_uri()])
    client_auth = ExtendedKeyUsageOID.CLIENT_AUTH
    issue(
        "server",
        Identity("server", "org"),
        server_default_host="nvflare-server",
        extra_extensions=[(x509.ExtendedKeyUsage([client_auth, ExtendedKeyUsageOID.SERVER_AUTH]), False)],
    )
    issue(
        "admin",
        Identity("automation@example.com", "org", "project_admin"),
        extra_extensions=[(x509.ExtendedKeyUsage([client_auth]), False)],
    )


if __name__ == "__main__":
    create_demo_pki(Path(sys.argv[1]))
