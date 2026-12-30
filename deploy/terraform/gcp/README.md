# Polis Studio on Google Cloud (Compute Engine + Docker Compose)

Creates, in **your own Google Cloud project**: one Ubuntu 24.04 VM, a
persistent data disk (Studio state, the key vault and local memory), a static
external IP, firewall rules, and optionally a Cloud Storage bucket for agent
memory. Polis reaches the bucket through Cloud Storage's S3-compatible XML API
(`https://storage.googleapis.com`) with an HMAC key of a service account that
can use only that bucket. Polis does not host anything for you.

## Before you start
- [Terraform](https://developer.hashicorp.com/terraform/install) 1.5 or newer.
- The gcloud CLI, signed in for Terraform: `gcloud auth application-default login`.
- The Compute Engine API enabled: `gcloud services enable compute.googleapis.com storage.googleapis.com --project <id>`.
- Set `project` in `terraform.tfvars` (the wizard leaves a placeholder).
- The Polis source must be reachable from the VM at `source_repo`.

## Apply
```bash
cd deploy/terraform/gcp
terraform init
terraform apply
terraform output backend_url
```
First boot takes about 10 minutes. Follow it with
`gcloud compute ssh polis --zone <zone> -- sudo tail -f /var/log/polis-setup.log`
(needs `ssh_cidr`, or use IAP). The startup script runs again on every boot
and only restarts the containers after the first time.

## HTTPS
Set `domain` and keep `tls = true`, then point the domain's DNS A record at the
`public_ip` output. Caddy on the VM gets a Let's Encrypt certificate once DNS
resolves. Without a domain the backend is plain HTTP on port 8080; narrow
`allowed_cidrs` in that case.

## Sizes
| size | machine | data disk | memory shards |
|---|---|---|---|
| small (~100 concurrent agents) | e2-standard-2 | 50 GB | 16 |
| medium (~1,000) | e2-standard-4 | 200 GB | 64 |
| large (~10,000) | n2-standard-16 | 500 GB | 256 |

## Good to know
- `terraform.tfvars`, the state and the VM's metadata contain the access token,
  the vault key and (with a bucket) the HMAC secret. Keep them private.
- `terraform destroy` deletes the data disk too; snapshot it first to keep
  memory. A non-empty bucket is not deleted.
