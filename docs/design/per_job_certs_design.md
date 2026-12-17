# Per-Job Certificates for Job Cells

This document describes per-job TLS credentials for job processes (SJ: server
job process, CJ: client job process). Before this change both job cells loaded
the same provisioned site certificates as their parent processes (SP: server
parent, CP: client parent), so every job process held the site's long-lived
private key.

## Problem

Job processes run job-supplied code (custom Executors, Controllers, third-party
training code). The cell creation paths gave them the site identity keys:

- SJ: `BaseServer.create_job_cell()` read `server.crt` / `server.key` from the
  server startup kit — identical to SP.
- CJ: `FederatedClientBase._create_cell()` read `client.crt` / `client.key`
  from the client startup kit — identical to CP.

Any code running inside a job could therefore read the site's private key and
impersonate the site indefinitely: register as a CP, decrypt message-level
traffic, or authenticate as the site after the job ends.

## Goal

Give each job process its own short-lived credential, scoped to one job, make
that credential the only one the job process refers to, and have container and
scheduler launchers withhold the site private keys from the job entirely.

Non-goals: certificate revocation (bounded validity plus job-workspace teardown
limit the exposure window instead) and HA deployments with multiple servers.

## Trust Model

```text
rootCA (private key exists only during provisioning)
├── server.crt / server.key        server startup kit      (unchanged)
├── client.crt / client.key        client startup kits     (unchanged)
└── job_ca.crt / job_ca.key        server startup kit ONLY (new)
        CA:TRUE, pathlen:0, job-CA marker URI
        └── per-job leaf certs, issued at job deploy time
              CN=<site name>, job and cell-scope URIs, bounded validity
```

Because the job CA chains to the existing root, no participant needs a new
trust anchor: a job cert presented together with `job_ca.crt` validates against
`rootCA.pem` with standard X.509 path validation, both in TLS handshakes and in
`verify_cert_chain()`.

Leaf certs keep `CN=<site name>` so every existing common-name-based identity
check continues to pass. The job binding is carried in URI Subject Alternative
Names (see below).

Only SP ever holds the job CA key. CP receives issued certificates; it does no
signing.

### Certificate URIs

Certificate attributes are https URI Subject Alternative Names under a root the
project owns, `https://nvidia.com/nvflare/v1/`. A private X.509 extension would
need an OID allocated under NVIDIA's enterprise arc (no reachable registrar),
and UUID-based `2.25` OIDs break Go's x509 parser; a domain-owned URI is
globally unique without a registry and is parsed natively by Go, `cryptography`
and OpenSSL. Readers match the root exactly, ignore URIs on other hosts, and
fail closed on a malformed URI under the root (`nvflare/fuel/sec/cert_uri.py`).

| URI | Placed on | Read by |
| --- | --------- | ------- |
| `.../v1/job/<job id>` | job leaf certs | FL layer: site-scope rejection, log messages |
| `.../v1/ca/job` | the job CA cert | FL layer: rejects anything the job CA issued at site scope |
| `.../v1/cell/<FQCN>` (one per allowed cell) | job leaf certs | cellnet: the cells the certificate may claim |

None of them is critical, so standard TLS stacks ignore them. None can be
stripped: the marker is inside the root-signed job CA cert, the job and cell
URIs inside the job-CA-signed leaf.

## Provisioning

`CertBuilder` gains an `enable_job_ca` option, on by default so every newly
provisioned project (including POC) gets the job CA. It can be turned off:

```yaml
builders:
  - path: nvflare.lighter.impl.cert.CertBuilder
    args:
      enable_job_ca: false
```

Provisioning generates one additional pair signed by the root:
`job_ca.crt` / `job_ca.key`, written to the **server** startup kit only, with
the key at mode 0600. The pair is persisted in the certificate state file so
re-provisioning reuses it (an expired stored job CA is regenerated). `pathlen:0`
prevents the job CA from issuing further CAs.

Client startup kits are unchanged. A server kit provisioned before this feature
has no job CA, so in secure mode every job deploy fails until the project is
re-provisioned; there is no mode in which jobs run on site certificates.
Re-provisioning an existing project adds the job CA (the root is reused from
the state file, so no other cert changes) and only the server kit needs to be
redeployed.

A customer-supplied root passed to `nvflare provision` is covered: `CertBuilder`
signs the job CA with whatever root key it holds. The distributed flow
(`nvflare cert` at the CA side, `nvflare package` at the site) is covered too:
`nvflare cert request` for a server generates the job CA key and a second CSR
on the server, `nvflare cert approve` signs it with the root using the same
profile, and `nvflare package` installs the pair in the server kit. The job CA
key never leaves the server.

## Runtime Issuance (SP)

A `JobCertIssuer` in the SP process loads `job_ca.crt` / `job_ca.key` from the
startup kit. In secure mode every job deploy needs it: if the kit has no job CA,
or the job CA has less than a minimum remaining validity (so jobs never get
certs that expire mid-run), the deploy fails with the reason recorded in the
job's deploy detail. Secure jobs never fall back to site certificates — a
downgrade would only be visible in a log line nobody reads.

During job deployment (`JobRunner._deploy_job`), for each participant the
issuer generates an RSA keypair and a leaf certificate:

- the subject CN matches the CN the site's own certificate presents: for the
  SJ it is read from the server certificate in the startup kit, and for each
  CJ it is the registered client name (registration enforces that this equals
  the client cert's CN) — so whatever identity enforcement passed with site
  certs passes with job certs
- URI SANs naming the job and the cells the credential may claim: `<owner>.<job id>`
  (the job cell and, implicitly, its descendants) and `<owner>.ws_transfer_<job id>`
  (the workspace-transfer bootstrap cell), where `<owner>` is the site's CP FQCN or
  `server`; behind a relay the CP FQCN already carries the relay prefix
- `notBefore` backdated a few minutes to tolerate clock skew between the
  issuing server and the sites that validate the cert seconds later
- `notAfter` = issue time + `job_cert_valid_days` (server `fed_server.json` or
  `resources.json`, `--set`, or `NVFLARE_JOB_CERT_VALID_DAYS`; default 30),
  clamped to the job CA's own expiry. There is no renewal, so this is the
  maximum job duration; set it for the longest job the server runs.

The issued credential is a PEM bundle: leaf cert followed by `job_ca.crt`
(so TLS peers can build the chain to the root), plus the private key PEM.

## Distribution

**SJ (local write).** After all apps are deployed to the server workspace
(`AppDeployer` recreates the run directory), SP writes the SJ credential into
the job run directory before the SJ process is launched.

When the job finishes, SP destroys the SJ credential before the run directory
is archived to the job store, so the workspace served by `download_job` never
contains it; CP destroys the CJ credential as soon as the CJ process has
exited. The credential is dead at that point: there is no renewal or reuse.

**CJ (push).** The job deploy message becomes per-site: the shared app bytes
stay a single payload reference, but each site's message carries an additional
header with that site's cert bundle and private key. The message travels over
the existing authenticated CP–SP channel (mTLS in secure mode). On the client,
the deploy processor writes the credential into the job run directory (key at
mode 0600) after the app passes signature verification and deploys.

No new channels, topics, or handshakes are introduced. SP generates the CJ
keypair and sends the private key together with the certificate. A CSR exchange
(CP generates the key, SP signs) would not change the trust model — SP holds the
job CA key and can already mint a certificate for any key it chooses — so it
would add a deploy round trip for nothing.

In secure mode the CP rejects a deploy request that carries no valid job
credential; the job is not deployed on site certificates.

## Workspace Layout

```text
<workspace>/
  startup/                  site certs (unchanged); server kit adds job_ca.*
  <run dir for job_id>/
    app_<site>/             deployed app (unchanged)
    job_cert/
      job.crt               leaf + job_ca.crt PEM bundle
      job.key               per-job private key, 0600
```

## Job Process Changes

At job-process startup, `security_init_for_job` refuses to start a secure job
whose run directory has no `job_cert/job.crt` + `job_cert/job.key`. The starter
configers then make those paths the process's `ssl_cert` / `ssl_private_key`,
so nothing in the job process refers to the site key any more; there is no
separate "job credential" configuration key. `ssl_root_cert` remains
`rootCA.pem`.

- `BaseServer.create_job_cell()` and `FederatedClientBase._create_cell()` use
  the job credential for the SJ/CJ cell, in both TLS roles (client and server
  certificate). Cellnet back-fills a missing role from `client.crt` /
  `server.crt` next to `rootCA.pem`; pinning both roles means no site
  certificate found in the startup directory can ever be presented by a job
  cell, in TLS or in message-level crypto. The Kubernetes bootstrap cell does
  the same.
- The startup content-integrity check (`signature.json` kits) no longer
  requires the site private key in job processes.
- The job process never registers with the server (it receives the CP's auth
  token and signature) and never asserts site identity, so it has no other use
  for the site key.

Non-secure mode and the simulator use no certificates at all, so the job
process keeps its site config untouched there.

## Site-Scope Rejection

A job cert is a valid `CN=<site>` certificate chaining to the project root, so
without extra checks job credentials could be replayed at site scope — most
notably to register a rogue CP (client registration accepts a caller-supplied
cert chain). All site-scope identity assertions funnel through
`IdentityVerifier.verify_common_name()` (client registration, admin login, and
the client's verification of the server), and no job cell ever legitimately
asserts identity there. Two rejections cover two distinct threats:

1. **Leaked job leaf key**: any certificate carrying the job URI is
   rejected. This is keyed on the URI, not the issuer, so it holds
   regardless of which CA issued the certificate (which also keeps future HA
   setups with multiple job CAs simple).
2. **Stolen job CA key**: an attacker holding `job_ca.key` can mint a clean
   site-named leaf *without* the job URI. The job CA certificate therefore
   carries a root-signed marker URI, and any presented chain containing
   a marked CA is rejected. The attacker cannot strip the marker (the job CA
   cert is signed by the root) and cannot validate without presenting it.

With both checks, compromise of the job CA key no longer escalates to site or
admin identity; its blast radius is job cells only.

## Job Binding in Cellnet

Site-scope rejection stops a job credential from acting as a site. Job binding
stops one job's credential from acting as another job's cell:

- Every TLS driver hands the raw peer certificate to `Connection.record_peer`
  (the F3 base class), which derives `PEER_CN` and stores the DER as
  `PEER_CERT` once for all transports. Drivers parse nothing.
- Cellnet enforces a generic scope rule: a certificate may carry
  cell-scope URIs, and a peer presenting one may only claim an FQCN equal to or
  under one of those cells (`cell_scopes` / `fqcn_in_scopes` in
  `nvflare/fuel/f3/cellnet/identity.py`, built on `FQCN.is_ancestor`). The
  check runs at the connection handshake (`ConnManager`) and again on the
  certificate exchanged for message-level crypto (`CredentialManager`). A
  certificate without cell URIs is unrestricted unless its issuer matches the
  locally installed job CA.
- The server loads `job_ca.crt` beside its root CA and requires critical
  `CA:TRUE/pathlen:0`. It compares normalized issuer names, including self-issued
  key rollover, and requires a valid job ID and job/bootstrap scopes owned by the
  certificate identity before replacing a connection or caching a certificate.
  Other issuers must use a distinct subject name. Nodes without this local CA
  retain the generic scope rule.
- Which cells a job credential lists is decided where it is issued
  (`job_cell_scopes` in `nvflare/private/fed/utils/job_cert_utils.py`): the job
  cell and the bootstrap cell under the owning CP or server.
  `site-1.<job B>.ws_transfer_<job A>` is under job B's cell
  and is rejected for job A's certificate.

The rule is one-directional on purpose: it constrains what a job cert may
claim, not which cert a job FQCN must present. Refusing to start a job cell
without a job credential is enforced at job startup (`security_init_for_job`),
not in the connection handshake.

## Site-Key Isolation by Launcher

With the job process no longer referring to the site key, launchers never ship
the `*.key` files of the startup kit (this includes `job_ca.key` on the server)
to a job process, and in secure mode they refuse to launch a job that has no
credential.

| Launcher | Startup kit delivered to the job | Job credential |
| -------- | -------------------------------- | -------------- |
| Process | same host workspace, same user — no filesystem isolation possible | run dir |
| Docker | `startup/` bound file by file, read-only, `*.key` omitted | read-write job workspace bind |
| Kubernetes | startup Secret without `*.key` | `NVFLARE_JOB_CERT` / `NVFLARE_JOB_KEY` in the per-pod credential Secret (`secretKeyRef` env) |
| Slurm (apptainer / pyxis) | keyless staged copy under the 0700 job dir, bound at `<workspace>/startup` | run dir bind |
| Slurm (`sandbox: none`) | bare host process — no isolation possible | run dir |

Docker and Slurm job processes reach the CP's internal listener over the
network. Job binding exists only on mTLS connections, and a clear-text listener
lets any process that can reach it claim any job FQCN, so in secure mode both
launchers refuse a parent link that is not mTLS (the client needs a
`listening_host` with scheme `stcp` and connection security `mtls`). The
shared-file parent transport is exempt: it carries no certificates and is
guarded by filesystem permissions, like the in-process launcher's local link.
Kubernetes job pods connect to the parent's external `stcp` listener with mTLS.

Kubernetes needs the environment route because the pod's bootstrap cell, which
downloads the run directory, exists before the run directory does. The job
process pops both variables and writes the credential into the run directory
(`_install_job_cert_from_env`) before creating the bootstrap cell, which
authenticates with the job credential only. Workspace bundles and result
uploads exclude `job_cert/` so the key travels only once.
A Secret volume at `<run dir>/job_cert` was rejected because kubelet would
create the run directory root-owned and break extraction for non-root pods.

## Compatibility

| Deployment | Behavior |
| ---------- | -------- |
| Server kit without job CA (pre-feature, `enable_job_ca: false`, `nvflare package` from a request made before job CA support) | Secure mode: every job deploy fails with an explicit error until the project is re-provisioned or the server is requested, approved and packaged again. Non-secure mode: unaffected |
| Server kit with job CA, matching client release (default for new provision and POC) | CJ certs pushed and used; SJ cert used; launchers withhold site keys |
| Server kit with job CA, older client release | Not supported: the old CJ would run on site certificates. Run matching releases |
| Non-secure mode / simulator | No certificates in use; feature inactive |
| Relays | Relays keep their provisioned site certs; CJs behind a relay use job certs |
| Managed Client API trainers | A trainer must never hold the site key. The job credential is the only TLS credential a trainer may receive. See the [task worker CellNet design](task_worker_cellnet_session.md) for task-worker networking. |

(Message-level encryption was verified to already support certificate chains:
`CredentialManager` loads multi-cert PEMs and `SimpleCellCipher` validates
leaf + intermediates against the root, so no changes were needed there.)
