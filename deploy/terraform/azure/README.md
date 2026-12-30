# Polis Studio on Azure (Linux VM + Docker Compose)

Creates, in **your own Azure subscription**: a resource group, one Ubuntu
24.04 VM, a Premium SSD managed data disk (Studio state, the key vault and
agent memory), a static public IP, a network and a network security group.
Polis does not host anything for you.

## Memory storage on Azure
Azure Blob Storage has no S3-compatible API, and MinIO's Azure gateway was
removed years ago, so Polis cannot use Blob directly. The choices are:
- `storage = "local"` (default): memory on the managed data disk. Simple,
  fast, and backed up with Azure disk snapshots.
- `storage = "minio"`: MinIO runs next to Polis on the same VM, storing on the
  same data disk. Use it if you want an S3 endpoint to move to elsewhere later;
  it does not add durability by itself.

## Before you start
- [Terraform](https://developer.hashicorp.com/terraform/install) 1.5 or newer.
- The Azure CLI, signed in: `az login` (and `az account set --subscription <id>`).
- The Polis source must be reachable from the VM at `source_repo`.

## Apply
```bash
cd deploy/terraform/azure
terraform init
terraform apply
terraform output backend_url
```
First boot takes about 10 minutes. To look at it, set `ssh_cidr`; if you gave
no `ssh_public_key`, get the generated key with
`terraform output -raw ssh_private_key > polis.key && chmod 600 polis.key`, then
`ssh -i polis.key polis@<public_ip> sudo tail -f /var/log/polis-setup.log`.

## HTTPS
Either set `domain` and point its DNS at `public_ip`, or set `dns_label` to get
`<label>.<location>.cloudapp.azure.com` with no DNS work. Keep `tls = true`;
Caddy gets a Let's Encrypt certificate by itself.

## Sizes
| size | VM | data disk | memory shards |
|---|---|---|---|
| small (~100 concurrent agents) | Standard_D2s_v5 | 64 GB | 16 |
| medium (~1,000) | Standard_D4s_v5 | 256 GB | 64 |
| large (~10,000) | Standard_D16s_v5 | 512 GB | 256 |

## Good to know
- `terraform.tfvars`, the state and the VM's custom data contain the access
  token, the vault key and the MinIO password. Keep them private.
- `terraform destroy` deletes the resource group, **including the data disk**;
  snapshot it first to keep memory.
