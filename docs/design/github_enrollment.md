# GitHub enrollment for FLARE projects

**Status** — Experimental prototype for a hackathon, workshop or customer proof of concept.

A project admin provisions and hosts the FLARE server and clients as usual, and
sites keep their locally provisioned startup kits. GitHub enrollment covers
users. An approved participant runs
`nvflare join github://OWNER/REPO` and receives a local startup kit for submitting
jobs with their own Python code. GitHub handles authentication, enrollment requests,
signing runs and delivery. No Dashboard, OAuth application, new website or always-on
provisioning service is required. The FLARE runtime remains separate.

## How the enrollment repository is set up

The project admin provisions the project as usual, creates a dedicated GitHub.com
repository with a README, then runs
`nvflare invite github://OWNER/REPO -p project.yml`.

The installed NVFlare package contains `enroll.yml` and the standalone
`signer.py` under `nvflare/tool/github_enrollment/`. `invite.py` in the same
package copies these files into the enrollment repository in one commit. The
repository uses the workflow version from the project admin's installation until
the project admin runs `invite` again.

- **Project admin machine.** The project admin retains the project definition, the root
  CA key, and the server, client and project administrator kits.
- **Enrollment repository.** Readers see `.github/workflows/nvflare-enroll.yml`,
  `enroll.py`, `project.json` and `participants.yml` on the default branch. Issues
  carry public requests. Actions artifacts carry public certificates.
- **Repository secret.** `NVFLARE_ENROLLMENT_KEY` holds the private key of the
  enrollment CA described below. The signing step receives it in memory on the runner.
- **Participant machine.** The participant keeps the private key, returned
  certificate chain, public root and generated startup kit.

Keep training code in separate repositories. Never commit the project admin's
workspace, `state/cert.json`, admin kits or private keys to the enrollment repository.

## The enrollment CA

Each `invite` creates an enrollment CA: an intermediate certificate signed by
the project root, named `nvflare-enrollment-ca`, with `pathlen:0`, client
authentication as its only extended key usage, and the root's expiry. Its
private key is the only key material that leaves the project admin's machine.

FLARE restricts what this CA can issue. A certificate whose issuer is the
enrollment CA is accepted only when its subject is exactly
`<github-username>@users.noreply.github.com`, organization `participants` and
role `lead`, with no subject alternative names. `check_enrolled_credential` in
`nvflare/fuel/sec/admin_cert.py` applies this rule at every identity gate:

- admin login and job signature verification (`validate_admin_leaf_cert`),
- the site and server identity challenge (`validate_identity_cert_usage`),
- the mTLS cell binding on both sides of a connection (`CellIdentityResolver.require_match`),
- site registration, which refuses enrolled certificates outright.

Chain validation forces a leaf's issuer name to equal the subject of the CA
that signed it, and `pathlen:0` leaves the enrollment CA only self-issued
intermediates that keep its name. The issuer name therefore identifies every
certificate that the enrollment key produced.

Whoever holds the enrollment key has the same power as whoever edits the
roster: adding `lead` users to the `participants` organization. Both belong to
the people with write access to the enrollment repository, which is why `invite`
uses a plain repository secret and leaves branch and environment rules to the
project admin. Server, client, `org_admin` and `project_admin` identities come from
the root key alone.
Running `invite` again rotates the enrollment key. Certificates from earlier keys
stay valid until the root expires.

## Setup and updates

The [administrator and participant guide](../user_guide/nvflare_cli/github_enrollment.md)
contains the runnable configuration, first enrollment and operating procedures.

`invite` reads the project file, the root CA from the provisioning state and
the newest `prod_NN` server kit. It leaves the provisioned kits unchanged, so a
failed run is repeated on its own. This prototype supports a directly reachable
mTLS server using its provisioned hostname and a GitHub.com repository with
Issues and Actions enabled.

1. Check locally that the project is provisioned, that the server is reachable
   over mTLS at its provisioned hostname, and that no site or administrator
   uses the `participants` organization.
2. Commit the public files to the default branch as one Git tree, without
   force. `project.json` carries the enrollment protocol version, the server
   address, the root certificate and the enrollment CA certificate. Create
   `participants.yml` with an empty list (`[]`) if it is missing and preserve
   an existing roster. Project admins approve participants by editing this YAML list
   of GitHub usernames. The `participants` section of `project.yml` defines the
   FLARE infrastructure and project administrator.
3. Send the base64-encoded enrollment key to `gh secret set` through stdin.
   Base64 provides transport encoding. The
   [GitHub CLI](https://cli.github.com/manual/gh_secret_set) encrypts the value
   for the repository.
4. The commit and the secret are separate operations. A run that stops between
   them leaves an enrollment CA without its key, and joins are rejected until
   `invite` runs again. No hosted enrollment is needed to run the server or
   existing clients.

## Issuance and trust

1. The CLI reads the public project profile and stops if its protocol version
   differs from the installed NVFlare. It checks the signed-in GitHub username
   against `participants.yml`, generates a local RSA key and submits only a
   base64 DER certificate signing request as the body of a new issue.
2. A GitHub-hosted runner uses the original `issues.opened` payload. The signer
   verifies the protocol version and the repository, and checks that the sender
   opened the issue. It independently matches the issue author's GitHub username
   against the roster without regard to case. Issue data stays out of shell commands.
3. The signer verifies the CSR signature, key and exact subject. It builds the
   subject as `<lowercase-username>@users.noreply.github.com`, with organization
   `participants` and role `lead`. It rejects other identities, extensions and
   roles. The certificate expires with the enrollment CA. The runner uploads
   just `client.crt`, holding the certificate and the enrollment CA certificate,
   in artifact `nvflare-ISSUE_NUMBER` for one day.
4. The CLI checks the certificate chain against the project root, the local
   private key, the enrollment CA as issuer and the exact subject. It uses
   FLARE's existing kit builder to assemble the local startup kit. The CLI needs
   no repository write permission.
5. The workflow run is titled `NVFlare enrollment #ISSUE_NUMBER`. While waiting,
   the CLI watches for that run and reports its link as soon as it ends without
   a certificate.

The workflow uses a narrow CSR format. General-purpose `nvflare cert approve`
assumes an administrator has authorized the request and supports multiple roles
and infrastructure certificates. Automatically approving arbitrary request ZIPs
after a roster check would let users choose another identity or organization.

## Limits and operating risks

- Approval follows the username. If another account claims a
  [released username](https://docs.github.com/en/account-and-profile/concepts/username-changes)
  that remains listed, it can enroll under the same FLARE identity.
- Everyone with write access to the enrollment repository, and every workflow in it,
  can enroll additional `lead` users. Keep write access with the project admins and
  unrelated automation out of this repo. Project admins who share write access more
  widely can add their own branch protection. See
  [GitHub's secure use guidance](https://docs.github.com/en/actions/reference/security/secure-use).
- The normal `lead` policy permits custom code and limits job management to the
  submitter's own jobs. `invite` reserves the `participants` organization for
  enrolled users, so no site belongs to it. Enrollment does not sandbox
  untrusted jobs. Use a dedicated CA, isolated compute and data appropriate
  to the project.
- The repository is the trust source for connection details and the root.
  Enrollment depends on GitHub availability, Actions capacity and the GitHub CLI.
  Participants can use issued kits without GitHub while the project is running.
- Remove the repository secret or disable the workflow to stop future issuance.
  Removing someone from the roster or deleting the repo leaves existing
  certificates valid. FLARE has no revocation, so `root_valid_days` bounds every
  issued kit. Retire the deployment when the project ends.

## Verification

Run the component tests from the checkout with
`python -m pytest tests/unit_test/tool/github_enrollment tests/unit_test/fuel/sec/enrolled_credential_test.py`.
They exercise real signing, setup and kit assembly with GitHub calls
replaced locally, and every FLARE identity gate against certificates minted with
the enrollment key. Validate workflow syntax with
`actionlint nvflare/tool/github_enrollment/enroll.yml`.

For a hosted acceptance run, use a disposable repository, a new project root, a
read-only roster member and an unlisted account. Verify that the former can
join, check status and submit a small training job. The latter must see the
rejected run within seconds and receive no certificate, even if they open an
issue directly. Inspect the workflow artifact for the public certificate chain,
and verify that an altered organization or role fails. Check the signed-in
project admin can run `invite` again without replacing the roster. Local tests cannot
establish those hosted permissions or runner behavior.
