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
import asyncio
import base64
import ipaddress
import logging
import os
import socket
import ssl
import threading
import time
from typing import Optional, Tuple
from urllib.parse import unquote, urlsplit

import grpc
from cryptography import x509

from nvflare.apis.fl_constant import ConnectionSecurity
from nvflare.fuel.f3.comm_config import CommConfigurator, get_grpc_config_options
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import hostname_verification_enabled
from nvflare.security.logging import secure_format_exception

log = logging.getLogger(__name__)

_HAPPY_EYEBALLS_DELAY = 0.25
_NAME_OVERRIDE = "grpc.ssl_target_name_override"
_DEFAULT_AUTHORITY = "grpc.default_authority"
# OpenSSL verify codes for a certificate that is valid, but not for the name or address that was dialed
_NAME_MISMATCH = (62, 64)


def use_aio_grpc():
    configurator = CommConfigurator()
    return configurator.use_aio_grpc(default=None)


class PendingProbeSockets:
    """Make a synchronous TLS probe interruptible while its connector stops."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sockets = set()
        self.closed = False
        self.stopped = threading.Event()
        self.resolver_job = None

    def _start_lookup(self, host, port):
        # getaddrinfo has no cancellation API. Keep at most one daemon lookup
        # per connector, and let shutdown release its waiting connector thread.
        with self.lock:
            if self.closed:
                raise ConnectionAbortedError("gRPC certificate probe was stopped")
            job = self.resolver_job
            if job and job["done"].is_set():
                job = None
                self.resolver_job = None
            if job and job["target"] != (host, port):
                raise OSError("another gRPC address lookup is in progress")
            if job is None:
                job = {"target": (host, port), "done": threading.Event()}
                self.resolver_job = job

                def lookup():
                    try:
                        job["addresses"] = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
                    except Exception as ex:
                        job["error"] = ex
                    finally:
                        job["done"].set()

                job["thread"] = threading.Thread(target=lookup, name="grpc-probe-dns", daemon=True)
                job["thread"].start()
        return job

    def resolve_addresses(self, host, port, timeout):
        job = self._start_lookup(host, port)
        deadline = None if timeout is None else time.monotonic() + timeout
        while not job["done"].wait(0.05):
            if self.stopped.is_set():
                raise ConnectionAbortedError("gRPC certificate probe was stopped")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("gRPC address lookup timed out")
        return self._lookup_result(job)

    async def resolve_addresses_aio(self, host, port):
        # The asyncio default executor waits for its getaddrinfo worker at process exit.
        job = self._start_lookup(host, port)
        while not job["done"].is_set():
            if self.stopped.is_set():
                raise ConnectionAbortedError("gRPC certificate probe was stopped")
            await asyncio.sleep(0.05)
        return self._lookup_result(job)

    def _lookup_result(self, job):
        if self.stopped.is_set():
            raise ConnectionAbortedError("gRPC certificate probe was stopped")
        if "error" in job:
            raise job["error"]
        return job["addresses"]

    def register(self, sock, replace=None):
        with self.lock:
            if replace is not None:
                self.sockets.discard(replace)
            if self.closed:
                sock.close()
                raise ConnectionAbortedError("gRPC certificate probe was stopped")
            self.sockets.add(sock)

    def release(self, sock):
        with self.lock:
            self.sockets.discard(sock)

    def cancel(self):
        with self.lock:
            self.closed = True
            self.stopped.set()
            sockets = tuple(self.sockets)
        for sock in sockets:
            try:
                socket.socket.shutdown(sock, socket.SHUT_RDWR)
            except OSError:
                sock.close()


def _proxy_for_target(host, port, options):
    opts = dict(options or ())
    if opts.get("grpc.enable_http_proxy") in (0, "0", False):
        return None
    bypass = os.environ["no_grpc_proxy"] if "no_grpc_proxy" in os.environ else os.environ.get("no_proxy", "")
    for entry in bypass.split(","):
        entry = entry.strip().lower()
        target = host.lower()
        if not entry:
            continue
        domain = entry.removeprefix(".")
        if domain and (target == domain or target.endswith("." + domain)):
            return None
        try:
            if "/" in entry and ipaddress.ip_address(host) in ipaddress.ip_network(entry, strict=False):
                return None
        except ValueError:
            pass

    if "grpc.http_proxy" in opts:
        proxy = opts["grpc.http_proxy"]
    else:
        proxy = None
        for name in ("grpc_proxy", "https_proxy", "http_proxy"):
            if name in os.environ:
                proxy = os.environ[name]
                break
    if not proxy:
        return None
    if isinstance(proxy, bytes):
        proxy = proxy.decode("utf-8")
    # Core ignores malformed or non-HTTP proxy URLs and connects directly.
    try:
        parsed = urlsplit(proxy)
        if parsed.scheme != "http" or not parsed.hostname:
            return None
        proxy_port = parsed.port or 443
    except ValueError:
        return None
    auth = None
    if parsed.username is not None:
        user = unquote(parsed.username)
        password = unquote(parsed.password or "")
        auth = base64.b64encode(f"{user}:{password}".encode("utf-8"))
    return parsed.hostname, proxy_port, auth


def _proxy_request(host, port, auth):
    target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    request = f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n".encode("ascii")
    if auth:
        request += b"Proxy-Authorization: Basic " + auth + b"\r\n"
    return request + b"\r\n"


def _check_proxy_response(response):
    status = response.split(b"\r\n", 1)[0].split()
    if len(status) < 2 or status[0] not in (b"HTTP/1.0", b"HTTP/1.1") or status[1] != b"200":
        raise OSError("gRPC HTTP proxy did not establish a tunnel")


def _remaining_time(deadline):
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("gRPC certificate probe timed out")
    return remaining


def _probe_config(params: dict, options, check_hostname: bool = True):
    host = params[DriverParams.HOST.value].strip("[]")
    port = int(params[DriverParams.PORT.value])
    opts = dict(options or ())
    authority = opts.get(_NAME_OVERRIDE) or opts.get(_DEFAULT_AUTHORITY)
    if isinstance(authority, bytes):
        authority = authority.decode("utf-8")
    if authority:
        try:
            target_name = str(ipaddress.ip_address(authority))
        except ValueError:
            target_name = urlsplit(f"//{authority}").hostname
    else:
        target_name = host

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = check_hostname
    if params.get(DriverParams.CONNECTION_SECURITY.value, ConnectionSecurity.MTLS) == ConnectionSecurity.TLS:
        # One-way TLS: the CA the channel trusts, and no client certificate.
        ca_cert = params.get(DriverParams.CUSTOM_CA_CERT.value) or params[DriverParams.CA_CERT.value]
        context.load_verify_locations(cafile=ca_cert)
    else:
        context.load_verify_locations(cafile=params[DriverParams.CA_CERT.value])
        context.load_cert_chain(
            certfile=params[DriverParams.CLIENT_CERT.value], keyfile=params[DriverParams.CLIENT_KEY.value]
        )
    context.set_alpn_protocols(["h2"])

    timeout = params.get(DriverParams.CONNECT_TIMEOUT.value, 60.0)
    return (
        context,
        host,
        port,
        target_name,
        None if timeout is None else float(timeout),
        _proxy_for_target(host, port, options),
    )


def _verified_peer_cert(tls) -> bytes:
    if tls.selected_alpn_protocol() != "h2":
        raise ssl.SSLError("gRPC listener did not negotiate h2")
    peer_cert = tls.getpeercert(binary_form=True)
    if not peer_cert:
        raise ssl.SSLError("gRPC listener did not present a certificate")
    cert = x509.load_der_x509_certificate(peer_cert)
    try:
        constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
    except x509.ExtensionNotFound:
        constraints = None
    if constraints and constraints.ca:
        raise ssl.SSLError("gRPC listener certificate must not be a CA")
    return peer_cert


def probe_grpc_peer_cert(
    params: dict, options=None, pending: PendingProbeSockets = None, check_hostname: bool = True
) -> bytes:
    """Verify the mTLS listener and return its leaf certificate for channel pinning.

    Python gRPC does not expose the server certificate of a client-side RPC. A
    separate TLS handshake is safe only if the subsequent gRPC channel trusts
    exactly the certificate observed here, rather than the whole CA again.

    With check_hostname off, the certificate is still verified against the CA.
    """
    context, host, port, target_name, timeout, proxy = _probe_config(params, options, check_hostname)
    pending = pending or PendingProbeSockets()
    deadline = None if timeout is None else time.monotonic() + timeout
    connect_host, connect_port = proxy[:2] if proxy else (host, port)
    addresses = pending.resolve_addresses(connect_host, connect_port, _remaining_time(deadline))
    last_error = None
    for index, (family, socktype, proto, _, address) in enumerate(addresses):
        remaining = _remaining_time(deadline)
        attempt_deadline = None
        if remaining is not None:
            # Reserve time for other addresses even if TCP connects and TLS stalls.
            address_count = len(addresses) - index
            attempt_deadline = deadline - (address_count - 1) * remaining / address_count
        active = None
        try:
            raw = socket.socket(family, socktype, proto)
            active = raw
            pending.register(raw)
            raw.settimeout(_remaining_time(attempt_deadline))
            raw.connect(address)
            if proxy:
                raw.settimeout(_remaining_time(attempt_deadline))
                raw.sendall(_proxy_request(host, port, proxy[2]))
                response = b""
                while b"\r\n\r\n" not in response and len(response) < 8192:
                    raw.settimeout(_remaining_time(attempt_deadline))
                    chunk = raw.recv(8192 - len(response))
                    if not chunk:
                        break
                    response += chunk
                _check_proxy_response(response)
            tls = context.wrap_socket(raw, server_hostname=target_name, do_handshake_on_connect=False)
            active = tls
            pending.register(tls, replace=raw)
            tls.settimeout(_remaining_time(attempt_deadline))
            tls.do_handshake()
            return _verified_peer_cert(tls)
        except ssl.SSLCertVerificationError:
            raise
        except OSError as ex:
            if pending.closed:
                raise
            last_error = ex
        finally:
            if active is not None:
                pending.release(active)
                active.close()
    raise last_error or OSError("gRPC listener address was not found")


async def probe_grpc_peer_cert_aio(params: dict, options=None, check_hostname: bool = True, *, pending=None) -> bytes:
    context, host, port, target_name, timeout, proxy = _probe_config(params, options, check_hostname)
    pending = pending or PendingProbeSockets()
    return await asyncio.wait_for(_probe_async(context, host, port, target_name, proxy, pending), timeout=timeout)


async def _probe_async(context, host, port, target_name, proxy, pending):
    connect_host, connect_port = proxy[:2] if proxy else (host, port)
    addresses = list(await pending.resolve_addresses_aio(connect_host, connect_port))
    if len(addresses) > 1:
        # Try the alternate address family next, even if DNS groups records by family.
        first_family = addresses[0][0]
        for index, info in enumerate(addresses[1:], start=1):
            if info[0] != first_family:
                addresses.insert(1, addresses.pop(index))
                break
    loop = asyncio.get_running_loop()

    async def attempt(info, start, start_next):
        await start.wait()
        timer = loop.call_later(_HAPPY_EYEBALLS_DELAY, start_next.set)
        try:
            return await _probe_address_aio(info, context, host, port, target_name, proxy)
        except ssl.SSLCertVerificationError:
            raise
        except (OSError, asyncio.IncompleteReadError):
            start_next.set()
            raise
        finally:
            timer.cancel()

    starts = [asyncio.Event() for _ in range(len(addresses) + 1)]
    starts[0].set()
    attempts = [asyncio.create_task(attempt(info, starts[i], starts[i + 1])) for i, info in enumerate(addresses)]
    remaining = set(attempts)
    last_error = None
    try:
        while remaining:
            completed, remaining = await asyncio.wait(remaining, return_when=asyncio.FIRST_COMPLETED)
            for task in completed:
                try:
                    return task.result()
                except ssl.SSLCertVerificationError:
                    raise
                except (OSError, asyncio.IncompleteReadError) as ex:
                    last_error = ex
        raise last_error or OSError("gRPC listener address was not found")
    finally:
        for task in remaining:
            task.cancel()
        await asyncio.gather(*attempts, return_exceptions=True)


async def _probe_address_aio(info, context, host, port, target_name, proxy):
    family, socktype, proto, _, address = info
    raw = socket.socket(family, socktype, proto)
    try:
        raw.setblocking(False)
        await asyncio.get_running_loop().sock_connect(raw, address)
        if proxy:
            reader, writer = await asyncio.open_connection(sock=raw, limit=8192)
        else:
            reader, writer = await asyncio.open_connection(sock=raw, ssl=context, server_hostname=target_name)
    except BaseException:
        raw.close()
        raise
    try:
        if proxy:
            writer.write(_proxy_request(host, port, proxy[2]))
            await writer.drain()
            response = await reader.readuntil(b"\r\n\r\n")
            _check_proxy_response(response)
            # Upgrade the CONNECT stream using the event-loop API available in Python 3.10.
            writer._transport = await asyncio.get_running_loop().start_tls(
                writer.transport, writer._protocol, context, server_side=False, server_hostname=target_name
            )
        return _verified_peer_cert(writer.get_extra_info("ssl_object"))
    finally:
        writer.transport.abort()


def get_grpc_client_credentials(params: dict, peer_cert: bytes = None):
    conn_security = params.get(DriverParams.CONNECTION_SECURITY.value, ConnectionSecurity.MTLS)
    if conn_security == ConnectionSecurity.TLS:
        # One-way SSL
        # For one-way SSL, only CA cert is needed, and no need for client cert and key.
        # We try to use custom CA cert if it's provided. This is because the client may connect to ALB or proxy
        # that provides its CA cert to the client.
        # If the custom CA cert is not provided, we'll use Flare provisioned CA cert.
        params[DriverParams.IMPLEMENTED_CONN_SEC] = "Client TLS: Custom CA Cert used"
        root_cert_file = params.get(DriverParams.CUSTOM_CA_CERT)
        if not root_cert_file:
            params[DriverParams.IMPLEMENTED_CONN_SEC] = "Client TLS: Flare CA Cert used"
            root_cert_file = params.get(DriverParams.CA_CERT.value)
        if not root_cert_file:
            raise RuntimeError(f"cannot get CA cert for one-way SSL: {params}")
        root_cert = _read_file(root_cert_file)
        return grpc.ssl_channel_credentials(root_certificates=root_cert)
    else:
        # For two-way SSL, we always use our own provisioned certs.
        # In the future, we may change to also support other ways to get cert and key.
        params[DriverParams.IMPLEMENTED_CONN_SEC] = "Client mTLS: Flare credentials used"
        root_cert = _read_file(params.get(DriverParams.CA_CERT.value))
        if peer_cert:
            # The probe validated this leaf against the configured CA. Trusting
            # it as the only anchor binds the RPC to the observed certificate.
            root_cert = ssl.DER_cert_to_PEM_cert(peer_cert).encode("ascii")
        cert_chain = _read_file(params.get(DriverParams.CLIENT_CERT))
        private_key = _read_file(params.get(DriverParams.CLIENT_KEY))
        return grpc.ssl_channel_credentials(
            certificate_chain=cert_chain, private_key=private_key, root_certificates=root_cert
        )


def _only_the_name_failed(ex: ssl.SSLCertVerificationError) -> bool:
    """Whether the probe found the certificate valid, but not for the name or address that was dialed."""
    return ex.verify_code in _NAME_MISMATCH


def _cert_host_name(peer_cert: bytes) -> str:
    """A host name that gRPC accepts the certificate for."""
    cert = x509.load_der_x509_certificate(peer_cert)
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        # gRPC goes by the common name only when the certificate has no subject alternative names
        common_names = cert.subject.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME)
        if common_names and common_names[0].value:
            return str(common_names[0].value)
        raise ValueError("gRPC listener certificate has no subject alternative name and no common name")
    dns_names = san.get_values_for_type(x509.DNSName)
    for name in dns_names:
        if "*" not in name:
            return name
    addresses = san.get_values_for_type(x509.IPAddress)
    if addresses:
        return str(addresses[0])
    if dns_names:
        # "*.example.com" is valid for any one label in its place
        return "host" + dns_names[0][1:]
    raise ValueError("gRPC listener certificate has no DNS name and no IP address")


def probe_grpc_listener(params: dict, options=None, pending: PendingProbeSockets = None) -> Tuple[bytes, Optional[str]]:
    """Verify the listener and return its leaf certificate and the name the channel has to check it against.

    The name is None when the certificate is valid for the host being connected to: nothing changes then.
    gRPC always checks the certificate against a name and has no switch for that. So when the certificate is
    not valid for the host, and the site explicitly disabled tls_verify_hostname, the name is one the
    certificate itself carries, and the channel's check passes for any certificate the CA issued, as it does
    in the other drivers. With tls_verify_hostname true, such a certificate is rejected here.
    """
    # read first, whatever the probe finds: a process reports once that the check is off
    check_host = hostname_verification_enabled(default=True, params=params)
    try:
        return probe_grpc_peer_cert(params, options, pending), None
    except ssl.SSLCertVerificationError as ex:
        if check_host or not _only_the_name_failed(ex):
            raise
    peer_cert = probe_grpc_peer_cert(params, options, pending, check_hostname=False)
    return peer_cert, _cert_host_name(peer_cert)


async def probe_grpc_listener_aio(params: dict, options=None, pending=None) -> Tuple[bytes, Optional[str]]:
    check_host = hostname_verification_enabled(default=True, params=params)
    try:
        return await probe_grpc_peer_cert_aio(params, options, pending=pending), None
    except ssl.SSLCertVerificationError as ex:
        if check_host or not _only_the_name_failed(ex):
            raise
    peer_cert = await probe_grpc_peer_cert_aio(params, options, check_hostname=False, pending=pending)
    return peer_cert, _cert_host_name(peer_cert)


def _one_way_tls_checks_the_host(params: dict) -> bool:
    """Whether a one-way TLS channel is left with gRPC's own check of the host it connects to.

    It is unless the site explicitly turns the host name check off. It also is when the channel trusts a custom CA,
    whatever the site setting: such a CA may issue certificates outside the project, so the host name is
    what tells the server's certificate from any other certificate of that CA.
    """
    return hostname_verification_enabled(
        default=True, params=params, required=bool(params.get(DriverParams.CUSTOM_CA_CERT.value))
    )


def probe_grpc_tls_name(params: dict, options=None, pending: PendingProbeSockets = None) -> Optional[str]:
    """One-way TLS: the name the channel has to check the listener certificate against, as probe_grpc_listener.

    The drivers probe a one-way TLS listener only for this, and only while the host name check is off and
    the channel trusts the project CA. If the probe fails, the name is None and gRPC checks the host it
    connects to.
    """
    if _one_way_tls_checks_the_host(params):
        return None
    try:
        return probe_grpc_listener(params, options, pending)[1]
    except Exception as ex:
        log.debug(f"gRPC checks the host name: the listener could not be probed: {secure_format_exception(ex)}")
        return None


async def probe_grpc_tls_name_aio(params: dict, options=None, pending=None) -> Optional[str]:
    if _one_way_tls_checks_the_host(params):
        return None
    try:
        return (await probe_grpc_listener_aio(params, options, pending))[1]
    except Exception as ex:
        log.debug(f"gRPC checks the host name: the listener could not be probed: {secure_format_exception(ex)}")
        return None


def prepare_grpc_client_tls(params: dict, options=None, pending: PendingProbeSockets = None):
    """Select credentials and a name for an explicitly relaxed gRPC connection."""
    if params.get(DriverParams.CONNECTION_SECURITY.value, ConnectionSecurity.MTLS) == ConnectionSecurity.TLS:
        return None, probe_grpc_tls_name(params, options, pending)
    if hostname_verification_enabled(default=True, params=params):
        return None, None
    return probe_grpc_listener(params, options, pending)


async def prepare_grpc_client_tls_aio(params: dict, options=None, pending=None):
    if params.get(DriverParams.CONNECTION_SECURITY.value, ConnectionSecurity.MTLS) == ConnectionSecurity.TLS:
        return None, await probe_grpc_tls_name_aio(params, options, pending)
    if hostname_verification_enabled(default=True, params=params):
        return None, None
    return await probe_grpc_listener_aio(params, options, pending)


def get_grpc_site_name_options(params: dict, options):
    """Use site certificate-name options for runtime channels."""
    site_config = CommConfigurator.get_site_tls_config()
    if site_config is None or DriverParams.GRPC_OPTIONS in params:
        # Standalone callers and selected kits supply their own options.
        return options

    name_keys = (_NAME_OVERRIDE, _DEFAULT_AUTHORITY)
    site_options = get_grpc_config_options(site_config) or ()
    merged = [option for option in options or () if option[0] not in name_keys]
    merged.extend(option for option in site_options if option[0] in name_keys)
    return merged


def get_grpc_client_options(base_options=None, cert_name: str = None) -> list:
    """Channel options for a secure client channel that checks the listener certificate against cert_name."""
    options = list(base_options or [])
    if cert_name:
        # gRPC also refuses a call whose authority the certificate is not valid for, so a configured
        # authority goes too: the channel then uses cert_name for both.
        options = [option for option in options if option[0] not in (_NAME_OVERRIDE, _DEFAULT_AUTHORITY)]
        options.append((_NAME_OVERRIDE, cert_name))
    return options


def get_grpc_server_credentials(params: dict):
    root_cert = _read_file(params.get(DriverParams.CA_CERT.value))
    cert_chain = _read_file(params.get(DriverParams.SERVER_CERT))
    private_key = _read_file(params.get(DriverParams.SERVER_KEY))

    conn_security = params.get(DriverParams.CONNECTION_SECURITY.value, ConnectionSecurity.MTLS)
    require_client_auth = False if conn_security == ConnectionSecurity.TLS else True

    if require_client_auth:
        params[DriverParams.IMPLEMENTED_CONN_SEC] = "Server mTLS: client auth required"
    else:
        params[DriverParams.IMPLEMENTED_CONN_SEC] = "Server TLS: client auth not required"

    return grpc.ssl_server_credentials(
        [(private_key, cert_chain)],
        root_certificates=root_cert,
        require_client_auth=require_client_auth,
    )


def _read_file(file_name: str):
    if not file_name:
        return None

    with open(file_name, "rb") as f:
        return f.read()
