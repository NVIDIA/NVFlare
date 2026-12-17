# Inviting GitHub users to a FLARE project

Use this guide for a hackathon, workshop or customer proof of concept where the
project admin hosts the FLARE server and clients. Participants use their own
GitHub accounts to get a FLARE startup kit and submit jobs from their laptops.

- [Chapter 1. Project admin](#chapter-1-project-admin) covers setting up enrollment and approving people.
- [Chapter 2. Participant](#chapter-2-participant) covers joining, submitting a job and downloading results.

## Install NVFlare and the GitHub CLI

Install the [GitHub CLI](https://cli.github.com/). The experimental `invite`
and `join` commands are part of NVFlare. If `gh --version` and `nvflare join --help`
both work, go directly to your chapter.

If you need the project's version of NVFlare, download the Python package
(`.whl` file) from the project admin. In the directory containing that wheel, run

```bash
python -m pip install ./nvflare-*.whl
nvflare join --help
```

**Project admins building from source** can run `python -m pip install -e .` from
the NVFlare checkout and `python -m pip wheel --no-deps . -w dist` to build
the wheel to share with participants.

## Chapter 1. Project admin

You need one dedicated GitHub repository, a trusted provisioning machine and
compute for the FLARE server and clients. The participant machines must be able
to reach the server. There is no enrollment server to operate.

**Use a dedicated project CA and isolated compute.** Anyone who controls the signing
workflow or the enrollment repository's settings can enroll additional participants.
Server, client and administrator certificates come from the root key, which stays
on your machine. Participants can submit their own Python code. Keep the provisioning
workspace and administrator credentials off the machines that run participant jobs.
Use data and infrastructure suitable for running that code.

### 1. Create the enrollment repository

Create a dedicated GitHub.com repository for enrollment with a README.
Run these commands on your trusted machine. Replace `my-org` with your GitHub
organization or account.

Choose the repository visibility before running `gh repo create`. The `--public`
option makes the roster, server address, requests and certificates public.
For a private project, use `--private` and grant participants **Read** access.

```bash
gh auth login --hostname github.com
gh auth status --hostname github.com
gh repo create my-org/flare-project --public --add-readme
```

- Keep write access with trusted project admins. Everyone who can write to this
  repository can enroll participants. Participants need to read the repo and
  open issues. Keep their jobs in separate repos.
- Confirm that Issues and Actions are enabled, and GitHub-hosted runners can use
  `actions/checkout` and `actions/upload-artifact`.
- Your GitHub credentials must allow workflow updates and secret installation.
  If a classic CLI login
  lacks the [workflow scope](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps),
  run `gh auth refresh -h github.com -s workflow`.

### 2. Provision the project and invite GitHub users

Create a new local directory outside the repository. Save the following as
`project.yml`. Replace `flare.example.org` with the reachable server hostname
and `admin@example.org` with your FLARE administrator identity.
The [enrollment design](../../design/github_enrollment.md) describes
what `invite` uploads and how the signing workflow checks identity.

```yaml
api_version: 3
name: flare-project
connection_security: mtls
participants:
  - {type: server, name: flare.example.org, org: hosts, fed_learn_port: 8002, admin_port: 8003}
  - {type: client, name: site-1, org: hosts}
  - {type: admin, name: admin@example.org, org: hosts, role: project_admin}
builders:
  - path: nvflare.lighter.impl.workspace.WorkspaceBuilder
  - path: nvflare.lighter.impl.static_file.StaticFileBuilder
    args: {scheme: grpc}
  - path: nvflare.lighter.impl.cert.CertBuilder
    args: {root_valid_days: 7}
  - path: nvflare.lighter.impl.signature.SignatureBuilder
```

The `participants` list defines the FLARE server, clients and project
administrator. Reserve the organization name `participants` for users
who enroll through GitHub.

Run the following from the directory containing `project.yml`. Replace
`my-org/flare-project` with the repository you just created.

```bash
nvflare provision -p project.yml
nvflare invite github://my-org/flare-project -p project.yml
```

The example sets `root_valid_days: 7` for a seven-day project. Set it to the
duration you need or omit it to use FLARE's default of 360 days. The lifetime
starts when provisioning creates the root CA. Every participant kit expires
with it.

`invite` creates an enrollment signing key that can issue participant
certificates only, and installs it as a GitHub **repository secret**. Use a
project created for this purpose.

Check for the following results.

- Local kits for `flare.example.org`, `site-1` and `admin@example.org` under
  `workspace/flare-project/prod_00/`. Keep the entire `state/` directory private.
- A commit on the default branch with `participants.yml`, `project.json`,
  `enroll.py` and `.github/workflows/nvflare-enroll.yml`.
- Under **Settings → Secrets and variables → Actions**, a repository secret
  named `NVFLARE_ENROLLMENT_KEY`. You never need to copy the key yourself.

### 3. Approve participants in GitHub

Open the **`participants.yml`** link printed by `nvflare invite` and click
**Edit**. This file is the only enrollment list. Replace the empty list
(`[]`) with the GitHub usernames you verified, one per line without `@`.

```yaml
- alice
- carol
```

Commit to the default branch. Participants can join as soon as the change lands.
For late arrivals, add another line and commit. Running `nvflare invite` again preserves
your edits.

If someone changes their GitHub username, remove the old entry and verify
the new username before adding it. [GitHub allows other people to claim a
released username](https://docs.github.com/en/account-and-profile/concepts/username-changes).

### 4. Start the federation and share the join command

Securely transfer each server or client kit to its corresponding host. Leave the
project administrator kit on the trusted machine. Start the server first, then
each client. Run this from the root of each respective kit on its host.

```bash
./startup/start.sh
```

From the original provisioning directory, verify that the server lists `site-1`.

```bash
nvflare system status --startup-kit workspace/flare-project/prod_00/admin@example.org/startup
```

Test with one approved account before inviting the full group. Share the
join command for your repository, the project end date, network or VPN
instructions and a sample FLARE job folder. If participants need the project's
NVFlare build, include a link to the Python wheel and the
[installation instructions](#install-nvflare-and-the-github-cli).

```bash
nvflare join github://my-org/flare-project
```

### 5. Resolve setup problems and end the project

- **`invite` stopped before secret installation.** Check your admin rights,
  workflow scope and any branch rules you added. Correct the problem and rerun
  `nvflare invite` from the same directory. Your startup kits stay as they are.
- **You provisioned again.** Rerun `nvflare invite` so the enrollment
  repository matches the newest `prod_NN` kits.
- **A participant was rejected.** Open the run link from their `join` output,
  titled **NVFlare enrollment #ISSUE**. Check that the issue author's username
  is in `participants.yml` and the CA is still valid. Ask the participant to retry
  after you correct the problem. Never request their private key.
- **The project is over.** Disable the enrollment workflow, remove the repository
  secret and shut down the project infrastructure. Removing a roster entry or
  deleting the repo leaves issued kits valid until the root CA expires. If the
  signing key may have leaked, rerun `nvflare invite` to replace it and
  review the list of enrolled users.

## Chapter 2. Participant

You need the exact join command from the project admin, an approved GitHub account
and network access to the FLARE server. You can work from your laptop without
cloning the enrollment repository or starting a FLARE client.

### 1. Sign in and join

Follow the [installation instructions](#install-nvflare-and-the-github-cli)
if you need NVFlare or the GitHub CLI.
If you already use `gh`, check the active account first. Sign in with
`gh auth login --hostname github.com` if needed.

```bash
gh api user --jq .login
```

Use a private local directory outside your code repository. Verify the repository
name with the project admin before joining. It supplies the public certificate that
your kit uses to trust the FLARE server.

```bash
mkdir -p ~/flare-project
cd ~/flare-project
nvflare join github://my-org/flare-project
```

The command opens an issue containing your **public certificate request**, waits
for GitHub Actions, verifies the returned certificate and builds your startup kit
locally. Keep the terminal open until the command prints the kit path. You never
need to edit the issue or download an artifact by hand.

FLARE uses your lowercase GitHub username to identify you. For example,
`Alice` gets `alice@users.noreply.github.com`.
Protect your kit like a password. Never commit it, share it or attach it to an issue.

### 2. Check connectivity

Use the startup directory inside the kit printed by `join`. The example below
assumes project `flare-project` and GitHub username `alice`. Substitute your own values.

```bash
KIT="$PWD/workspace/flare-project/prod_00/alice@users.noreply.github.com/startup"
nvflare system status --startup-kit "$KIT"
```

Look for the server and at least one available client. If the server is
reachable but no clients appear, ask the project admin whether the clients are ready.

### 3. Submit a job and retrieve results

Replace `./my-job` with the path to an exported FLARE job directory containing
`meta.json` and the application files. Start with the project admin's example job.

```bash
nvflare job submit -j ./my-job --startup-kit "$KIT"
```

Copy the returned job ID into `JOB_ID` below. Run these commands in the same
terminal so that `KIT` still points to your startup directory.

```bash
JOB_ID="paste-your-job-id-here"
nvflare job wait "$JOB_ID" --startup-kit "$KIT"
nvflare job download "$JOB_ID" -o ./results --startup-kit "$KIT"
```

Once enrolled, you communicate directly with FLARE. Keep using the same kit
for subsequent jobs for the life of the project.

### 4. Troubleshoot joining

- **Account missing from roster.** Run `gh api user --jq .login`. Confirm you
  are using the invited account and send the project admin that username.
- **Your request was rejected.** Send the project admin the run link
  printed by `join`.
- **A different enrollment protocol.** Install the NVFlare wheel the project admin shared.
- **No certificate after five minutes.** Send the project admin the issue link
  printed by `join`. If Actions is busy, retry with
  `nvflare join github://my-org/flare-project --timeout 600`. Each retry makes a new
  key and request. A previous download cannot complete a new request.
- **Kit already exists.** Use your existing kit. If you need another one,
  select a different directory with `-w ./replacement` when joining.
- **Status cannot reach the server.** Check the kit path, VPN and project end
  date. Ask the project admin to verify the server address and ports. Never send
  `client.key` or the full kit to troubleshoot a connection.
