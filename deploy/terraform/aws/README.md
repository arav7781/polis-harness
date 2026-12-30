# Polis Studio on AWS (EC2 + Docker Compose)

Creates, in **your own AWS account**: one Ubuntu 24.04 EC2 instance, an
encrypted EBS data disk (Studio state, the key vault and local memory), an
Elastic IP, a security group, and optionally an S3 bucket for agent memory with
an IAM user whose key can use only that bucket. On first boot the instance
installs Docker, clones Polis, writes `deploy/.env` and runs
`docker compose up`. Polis does not host anything for you.

## Before you start
- [Terraform](https://developer.hashicorp.com/terraform/install) 1.5 or newer.
- The AWS CLI, signed in: `aws configure` (or `aws sso login`).
- A **default VPC** in the region (new accounts have one). If you deleted it,
  run `aws ec2 create-default-vpc`.
- The Polis source must be reachable from the server at `source_repo`. If the
  repository is private, push it somewhere the server can clone, or set
  `POLIS_BACKEND_IMAGE`/`POLIS_STUDIO_IMAGE` to images in your own registry.

## Apply
```bash
cd deploy/terraform/aws
# terraform.tfvars comes from the setup wizard (or write it by hand, see variables.tf)
terraform init
terraform apply
terraform output backend_url
```
First boot takes about 10 minutes (it builds the images). Follow it with
`sudo tail -f /var/log/polis-setup.log` over SSH (set `ssh_cidr` and
`ssh_key_name`) or with EC2 Instance Connect / the serial console.

## HTTPS
Set `domain` and keep `tls = true`. Point the domain's DNS A record at the
`public_ip` output (or set `route53_zone_id` and Terraform creates the record).
Caddy on the server then gets a Let's Encrypt certificate by itself; until DNS
resolves, HTTPS will not work. Without a domain the backend is plain HTTP on
port 8080: fine for a trial, but the token travels unencrypted, so narrow
`allowed_cidrs` to your own network.

## Sizes
| size | instance | data disk | memory shards |
|---|---|---|---|
| small (~100 concurrent agents) | t3.large | 50 GB | 16 |
| medium (~1,000) | m6i.xlarge | 200 GB | 64 |
| large (~10,000) | m6i.4xlarge | 500 GB | 256 |

These are starting points, not guarantees; see `deploy/README.md`.

## Good to know
- `terraform.tfvars` and the Terraform state contain the access token, the
  vault key and (with a bucket) the S3 key. Keep them private; use a remote
  state backend with encryption for anything serious.
- The same secrets are in the instance user data, readable by anyone who can
  call `ec2:DescribeInstanceAttribute` or log in to the instance.
- Costs: the instance, EBS disk, Elastic IP and S3 are billed by AWS to you.
  `terraform destroy` removes everything, **including the data disk**; take an
  EBS snapshot first if you want to keep memory. A non-empty bucket is not
  deleted.
