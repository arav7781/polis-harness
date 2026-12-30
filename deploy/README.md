# Deploying Polis Studio

Polis Studio has two parts:

- **the backend** (`python -m polis.studio.server`, port 8080): runs flows and
  agents, keeps the encrypted key vault and the agent memory (Engram);
- **the web app** (Next.js, port 3000): the UI. It talks to whichever backend
  you connect it to; the address and token are entered in its setup wizard and
  kept in your browser.

You run both **in your own cloud account or on your own servers**. Polis does
not host a backend for you and never sees your provider keys: you enter them in
the web app, and they are stored encrypted in your backend's key vault.

The setup wizard in the web app (`/setup`) asks where the backend should run and
generates the files below already filled in (token, vault key, sizes, storage).
Everything here also works by hand.

## Which option?

| You have | Use | Files |
|---|---|---|
| Just want to try it on this computer | Docker Compose, or Python + `npm run dev` | `docker-compose.yml` |
| A Linux server or VM (on-prem or any cloud) | `onprem/install.sh` (installs Docker if you agree) | `onprem/install.sh` |
| A server that already runs Docker | Docker Compose | `docker-compose.yml`, `.env.example` |
| An AWS account | Terraform: EC2 + Docker Compose + EBS (+ S3) | `terraform/aws/` |
| A Google Cloud project | Terraform: Compute Engine + persistent disk (+ GCS) | `terraform/gcp/` |
| An Azure subscription | Terraform: Linux VM + managed disk (+ MinIO) | `terraform/azure/` |
| A Kubernetes cluster (EKS, GKE, AKS, on-prem...) | Helm chart | `helm/polis/` |

The cloud options deliberately use one VM with Docker Compose: it is the
easiest to understand, costs one machine, and needs no Kubernetes knowledge. If
you already run Kubernetes, use the Helm chart.

## Sizes

| size | aimed at | VM (AWS / GCP / Azure) | memory shards | data disk |
|---|---|---|---|---|
| small | ~100 agents at once | t3.large / e2-standard-2 / D2s_v5 | 16 | 50-64 GB |
| medium | ~1,000 agents at once | m6i.xlarge / e2-standard-4 / D4s_v5 | 64 | 200-256 GB |
| large | ~10,000 agents at once | m6i.4xlarge / n2-standard-16 / D16s_v5 | 256 | 500-512 GB |

Honest caveats:
- These are starting points, not benchmarks of this deployment. Agents spend
  most of their time waiting on model APIs, so the real limit is usually your
  model providers' rate limits and budget, not CPU here.
- The backend is a single process (one replica) today. The large size is a
  big single machine, not a cluster. On Kubernetes only the web app scales out.
- Memory shards spread writes so that many agents do not contend on one file
  or object. More shards help many concurrent writers; they do not make a
  single agent faster. Changing `POLIS_ENGRAM_SHARDS` after data exists should
  be treated as a migration (check the Engram docs, `docs/ENGRAM.md`).
- Watch disk use; memory grows with every run. Snapshot the data disk (or
  version the bucket) for backups.

## Backend settings (environment variables)

| Variable | Default | What it is |
|---|---|---|
| `POLIS_STUDIO_TOKEN` | generated and printed at start (dev only) | Access token. The web app sends it as `Authorization: Bearer <token>`. **Required in production.** |
| `POLIS_STUDIO_ORIGINS` | `http://localhost:3000` | Comma list of web origins allowed to call the API (CORS): where the web app is opened from. |
| `POLIS_DATA_DIR` | `/data` | Studio state, the encrypted key vault and local memory storage. Put it on a persistent disk. |
| `POLIS_VAULT_KEY` | none | 32-byte urlsafe base64 key that encrypts provider API keys in the vault. Keep it safe; changing it makes stored keys unreadable. |
| `POLIS_ENGRAM_URL` | `$POLIS_DATA_DIR/engram` | Memory storage: a local path, or `s3://bucket/prefix?endpoint=...&region=...` for any S3-compatible store. |
| `POLIS_ENGRAM_SHARDS` | `16` | Number of memory shards (16 / 64 / 256 for small / medium / large). |
| `AWS_ACCESS_KEY_ID` | none | Access key for the S3-compatible store (AWS IAM key, GCS HMAC access ID, MinIO user). |
| `AWS_SECRET_ACCESS_KEY` | none | Secret for that key. |
| `POLIS_DEPLOY_MODE` | none | Optional, informational: `cloud`, `onprem` or `local` (shown by `GET /api/info`). |
| `POLIS_DEPLOY_TARGET` | none | Optional, informational: `aws`, `gcp`, `azure`, `kubernetes`, `docker`, `bare-metal` or `local`. |

Make a token and a vault key:

```bash
python3 -c "import os,base64;print(base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip('='))"   # token
python3 -c "import os,base64;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"               # vault key
```

Provider keys (OpenAI, Anthropic, ...) are **not** deployment settings: add
them in the web app under Connections.

### Docker Compose settings (only in `deploy/.env`)

| Variable | Default | What it is |
|---|---|---|
| `COMPOSE_PROFILES` | empty | `s3` runs MinIO, `tls` runs Caddy with automatic HTTPS; e.g. `s3,tls`. |
| `POLIS_DOMAIN` | empty | Domain for the `tls` profile. DNS must point at the server; ports 80 and 443 open. |
| `POLIS_BIND` | `0.0.0.0` | Address ports 8080/3000 listen on; `127.0.0.1` with `tls` so only Caddy is public. |
| `POLIS_BACKEND_PORT` / `POLIS_STUDIO_PORT` | `8080` / `3000` | Host ports. |
| `POLIS_DATA_HOST` | `polis-data` | Docker volume name or absolute host path mounted at `/data`. |
| `POLIS_MINIO_HOST` | `minio-data` | Same, for MinIO's data. |
| `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` | `polis` / none | MinIO credentials (password at least 8 characters). Use the same values for `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`. |
| `POLIS_MINIO_BUCKET` | `polis-engram` | Bucket created in MinIO on start. |
| `POLIS_MINIO_IMAGE` | `minio/minio:latest` | MinIO image. MinIO's free community images are no longer updated regularly; pin a tag you trust, or use another S3-compatible store. |
| `POLIS_BACKEND_IMAGE` / `POLIS_STUDIO_IMAGE` | `polis-backend:local` / `polis-studio:local` | Image names (set to your registry's images to pull instead of building). |

## Memory storage choices

| Store | `POLIS_ENGRAM_URL` | Keys |
|---|---|---|
| Local disk (default) | empty, or a path such as `/data/engram` | none |
| AWS S3 | `s3://my-bucket/engram?region=ap-south-1` | IAM access key |
| Google Cloud Storage | `s3://my-bucket/engram?endpoint=https://storage.googleapis.com&region=auto` | HMAC key of a service account (Cloud Storage's S3-compatible XML API) |
| MinIO or another S3-compatible store | `s3://polis-engram/engram?endpoint=http://minio:9000&region=us-east-1` | MinIO user and password |
| Azure | local disk on a managed disk (default), or MinIO on the VM | Azure Blob has no S3 API and MinIO's Azure gateway is gone, so Blob is not supported directly. |

## Quick starts

Try it on this computer (Docker):

```bash
cp deploy/.env.example deploy/.env    # fill in POLIS_STUDIO_TOKEN and POLIS_VAULT_KEY
docker compose -f deploy/docker-compose.yml up --build
# backend http://localhost:8080, web app http://localhost:3000
```

Without Docker:

```bash
pip install -e ".[studio]"
POLIS_DATA_DIR=./.polis-data python -m polis.studio.server --host 127.0.0.1 --port 8080
cd studio && npm install && npm run dev
```

A Linux server: `sudo bash deploy/onprem/install.sh`.

Clouds: `cd deploy/terraform/<aws|gcp|azure>`, put the wizard's
`terraform.tfvars` there, then `terraform init && terraform apply`. Each folder's
README lists what it creates and what it costs you.

Kubernetes:

```bash
docker build -f deploy/backend.Dockerfile -t <registry>/polis-backend:0.3.0 .
docker build -f deploy/studio.Dockerfile -t <registry>/polis-studio:0.3.0 .
docker push <registry>/polis-backend:0.3.0 && docker push <registry>/polis-studio:0.3.0
helm upgrade --install polis deploy/helm/polis -n polis --create-namespace -f polis-values.yaml
```

With local storage the backend is a StatefulSet with its own volume; with S3
storage it is a Deployment with a small volume for Studio state and the vault.
For HTTPS, install an ingress controller and cert-manager, then set
`ingress.enabled`, `ingress.host` and `ingress.tls.enabled`.

## Connecting the web app

Open the web app's setup wizard (`/setup`). If you used its generated files, it
already knows the address and token and keeps checking until the backend
answers. Otherwise enter, in its connect step:

- **Backend URL**: `https://<your domain>` with HTTPS, otherwise
  `http://<server address>:8080` (Terraform prints it as `backend_url`);
- **Token**: `POLIS_STUDIO_TOKEN`.

The web app's own address must be in `POLIS_STUDIO_ORIGINS`, or the browser
will block the calls. A web app served over HTTPS cannot call a plain-HTTP
backend (mixed content), so use the `tls` option whenever the web app is on
HTTPS.

## Security notes

- `deploy/.env`, `terraform.tfvars`, Terraform state and Helm values generated
  by the wizard contain the token and the vault key. Do not commit them.
- Without TLS the token crosses the network in plain text. Use HTTPS, or keep
  the backend on a private network / VPN.
- The containers run as an unprivileged user (uid 10001).
