# Enroll a FLARE site on Kubernetes

Deploy a server and enroll `site-1` on CPU with generated Helm charts.
When you install the site chart, cert-manager creates the site's key and
certificate in the `site-1-tls` Secret. The site mounts it for mutual TLS.
The private key stays in Kubernetes.

The demo root signs the server and issuer certificates. Its private key exists
only in memory. Each kit gets the public `rootCA.pem`. The issuer key in the
`cert-manager` namespace lets cert-manager sign the site certificate.
The server verifies `site-1 → issuer → root` and the site verifies `server → root`.

## Install

- In a virtual environment, install NVFlare 2.10 and run `nvflare examples get k8s-site-enrollment`.
  From source, run `python -m pip install -e .` at the repository root and
  `cd examples/advanced/k8s-site-enrollment`.
- Set `NVFLARE_IMAGE` to a matching, tagged [FLARE image](https://github.com/NVIDIA/NVFlare/blob/main/docker/README.md)
  with the `K8S` extra and `org_from_cert=true` support. Make it available to the cluster.
- Use Helm, kubectl, a default StorageClass for ReadWriteOnce volumes and
  [cert-manager](https://cert-manager.io/docs/installation/kubectl/) with its default settings.
  You need permission to create a namespace, a Secret in `cert-manager` and a `ClusterIssuer`.

Use a dedicated test cluster with trusted certificate requesters. Any namespace
can use the issuer, and both FLARE service accounts can read Secrets in the shared demo namespace.

## Code Structure

```text
k8s-site-enrollment/
├── demo_pki.py            # Root, issuer, server, job CA and admin credentials
├── issuer.yaml            # Demo ClusterIssuer
├── project.yml            # Participants and public root
├── k8s.yaml               # Deployment settings
├── site-certificate.yaml  # Site identity and TLS Secret name
├── workspace-pvcs.yaml    # Server and site volumes
└── README.md
```

## Run Job

Use one Bash session in `k8s-site-enrollment`. Verify `kubectl config current-context`
first. Keep the signing keys in `$WORK_DIR` private.

### Create the issuer

```bash
set -euo pipefail
: "${NVFLARE_IMAGE:?Set NVFLARE_IMAGE to your tagged FLARE runtime image}"
NAMESPACE=k8s-site-enrollment
kubectl create namespace "$NAMESPACE"
umask 077
WORK_DIR=$(mktemp -d)
printf 'WORK_DIR=%q\n' "$WORK_DIR"
PKI="$WORK_DIR/pki"
python demo_pki.py "$PKI"

kubectl -n cert-manager create secret tls nvflare-site-enrollment-demo-ca \
    --cert="$PKI/issuer.crt" --key="$PKI/issuer.key"
kubectl create -f issuer.yaml
kubectl wait --for=condition=Ready clusterissuer/nvflare-site-enrollment-demo --timeout=2m
```

### Prepare the startup kits

Only the server and admin need credentials locally. For the site,
`parent.tls_secret` in [k8s.yaml](k8s.yaml) must match `spec.secretName` in
[site-certificate.yaml](site-certificate.yaml) (`site-1-tls`). The server ignores this setting.

```bash
cp project.yml "$PKI/project.yml"
nvflare provision -p "$PKI/project.yml" -w "$WORK_DIR/workspace"
KITS="$WORK_DIR/workspace/k8s-site-enrollment/prod_00"
cp "$PKI"/{server.crt,server.key,job_ca.crt,job_ca.key} "$KITS/server/startup/"
cp "$PKI/admin.crt" "$KITS/automation@example.com/startup/client.crt"
cp "$PKI/admin.key" "$KITS/automation@example.com/startup/client.key"

sed "s|IMAGE_REFERENCE|$NVFLARE_IMAGE|" k8s.yaml > "$WORK_DIR/k8s.yaml"
SERVER="$WORK_DIR/server"
SITE="$WORK_DIR/site-1"
nvflare deploy prepare "$KITS/server" --config "$WORK_DIR/k8s.yaml" --output "$SERVER"
nvflare deploy prepare "$KITS/site-1" --config "$WORK_DIR/k8s.yaml" --output "$SITE"
cp site-certificate.yaml "$SITE/helm_chart/templates/"
```

### Install the server and enroll the site

Helm creates the site's Certificate and Deployment together. Kubernetes waits
for `site-1-tls`, then mounts `tls.crt` and `tls.key` as `startup/client.crt`
and `startup/client.key`.

```bash
kubectl -n "$NAMESPACE" apply -f workspace-pvcs.yaml
nvflare deploy k8s stage "$SERVER" --namespace "$NAMESPACE"
nvflare deploy k8s stage "$SITE" --namespace "$NAMESPACE"

helm upgrade --install server "$SERVER/helm_chart" --namespace "$NAMESPACE" \
    --set image.pullPolicy=IfNotPresent
helm upgrade --install site-1 "$SITE/helm_chart" --namespace "$NAMESPACE" \
    --set image.pullPolicy=IfNotPresent \
    --set persistence.workspace.claimName=nvflare-site-1-workspace
```

## Output

```bash
kubectl -n "$NAMESPACE" wait --for=condition=Ready certificate/site-1 --timeout=3m
kubectl -n "$NAMESPACE" rollout status deployment/server --timeout=5m
kubectl -n "$NAMESPACE" rollout status deployment/site-1 --timeout=5m
kubectl -n "$NAMESPACE" get certificate site-1
kubectl -n "$NAMESPACE" logs deployment/site-1 --tail=100
```

Expect `READY=True`, `SECRET=site-1-tls` and the log entry
`Successfully registered client:site-1 for project k8s-site-enrollment.`
Repeat the log command if needed. For pending issuance, run
`kubectl -n "$NAMESPACE" describe certificate site-1`.

## Next Steps

- [Submit a job](https://nvflare.readthedocs.io/en/main/user_guide/admin_guide/deployment/helm_chart.html) from a host that can reach the server Service.
- After renewal, run `kubectl -n "$NAMESPACE" rollout restart deployment/site-1`.
  FLARE reads the organization from the certificate at startup.

Delete only resources this run created. If setup exited early, return to the
example folder, set `NAMESPACE=k8s-site-enrollment` and reuse the printed `WORK_DIR` assignment.

```bash
kubectl delete -f issuer.yaml --ignore-not-found
kubectl -n cert-manager delete secret nvflare-site-enrollment-demo-ca --ignore-not-found
kubectl delete namespace "$NAMESPACE" --ignore-not-found
rm -r -- "$WORK_DIR"
```
