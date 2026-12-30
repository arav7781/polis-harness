# Polis Studio on AWS: one EC2 instance running Docker Compose, an encrypted
# EBS data disk, a fixed public IP, and optionally an S3 bucket for memory.
# Everything is created in your own AWS account; see README.md.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

locals {
  sizes = {
    small  = { instance_type = "t3.large", disk_gb = 50, shards = 16 }
    medium = { instance_type = "m6i.xlarge", disk_gb = 200, shards = 64 }
    large  = { instance_type = "m6i.4xlarge", disk_gb = 500, shards = 256 }
  }
  size          = local.sizes[var.size]
  instance_type = var.instance_type != "" ? var.instance_type : local.size.instance_type
  use_tls       = var.domain != "" && var.tls
  use_s3        = var.bucket != ""
  host          = var.domain != "" ? var.domain : aws_eip.polis.public_ip
  backend_url   = local.use_tls ? "https://${var.domain}" : "http://${local.host}:8080"
  studio_url    = local.use_tls ? "https://${var.domain}" : "http://${local.host}:3000"
  origins       = join(",", distinct(compact([var.allowed_origin, local.studio_url])))

  env_file = join("\n", compact([
    "POLIS_STUDIO_TOKEN=${var.studio_token}",
    "POLIS_VAULT_KEY=${var.vault_key}",
    "POLIS_STUDIO_ORIGINS=${local.origins}",
    "POLIS_ENGRAM_SHARDS=${local.size.shards}",
    "POLIS_DEPLOY_MODE=cloud",
    "POLIS_DEPLOY_TARGET=aws",
    "POLIS_DATA_HOST=/srv/polis-data/polis",
    local.use_s3 ? "POLIS_ENGRAM_URL=s3://${var.bucket}/engram?endpoint=https://s3.${var.region}.amazonaws.com&region=${var.region}" : "",
    local.use_s3 ? "AWS_ACCESS_KEY_ID=${aws_iam_access_key.engram[0].id}" : "",
    local.use_s3 ? "AWS_SECRET_ACCESS_KEY=${aws_iam_access_key.engram[0].secret}" : "",
    local.use_tls ? "COMPOSE_PROFILES=tls" : "",
    local.use_tls ? "POLIS_DOMAIN=${var.domain}" : "",
    local.use_tls ? "POLIS_BIND=127.0.0.1" : "",
  ]))
}

# --- Network: the account's default VPC -------------------------------------

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

data "aws_subnet" "chosen" {
  id = sort(data.aws_subnets.default.ids)[0]
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
}

resource "aws_security_group" "polis" {
  name_prefix = "${var.name}-"
  description = "Polis Studio"
  vpc_id      = data.aws_vpc.default.id

  dynamic "ingress" {
    for_each = local.use_tls ? [80, 443] : [8080, 3000]
    content {
      description = "Polis web"
      from_port   = ingress.value
      to_port     = ingress.value
      protocol    = "tcp"
      cidr_blocks = local.use_tls && ingress.value == 80 ? ["0.0.0.0/0"] : var.allowed_cidrs
    }
  }

  dynamic "ingress" {
    for_each = var.ssh_cidr != "" ? [var.ssh_cidr] : []
    content {
      description = "SSH"
      from_port   = 22
      to_port     = 22
      protocol    = "tcp"
      cidr_blocks = [ingress.value]
    }
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# --- Storage ----------------------------------------------------------------

resource "aws_ebs_volume" "data" {
  availability_zone = data.aws_subnet.chosen.availability_zone
  size              = local.size.disk_gb
  type              = "gp3"
  encrypted         = true
  tags              = { Name = "${var.name}-data" }
}

resource "aws_s3_bucket" "engram" {
  count  = local.use_s3 ? 1 : 0
  bucket = var.bucket
}

resource "aws_s3_bucket_public_access_block" "engram" {
  count                   = local.use_s3 ? 1 : 0
  bucket                  = aws_s3_bucket.engram[0].id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# A key that can use only this bucket, written to the server's deploy/.env.
resource "aws_iam_user" "engram" {
  count = local.use_s3 ? 1 : 0
  name  = "${var.name}-engram"
}

resource "aws_iam_user_policy" "engram" {
  count = local.use_s3 ? 1 : 0
  name  = "${var.name}-engram-bucket"
  user  = aws_iam_user.engram[0].name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:ListBucket", "s3:GetBucketLocation"]
        Resource = [aws_s3_bucket.engram[0].arn]
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
        Resource = ["${aws_s3_bucket.engram[0].arn}/*"]
      },
    ]
  })
}

resource "aws_iam_access_key" "engram" {
  count = local.use_s3 ? 1 : 0
  user  = aws_iam_user.engram[0].name
}

# --- Server -----------------------------------------------------------------

resource "aws_eip" "polis" {
  domain = "vpc"
  tags   = { Name = var.name }
}

resource "aws_instance" "polis" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = local.instance_type
  subnet_id              = data.aws_subnet.chosen.id
  vpc_security_group_ids = [aws_security_group.polis.id]
  key_name               = var.ssh_key_name != "" ? var.ssh_key_name : null

  root_block_device {
    volume_size = 40
    volume_type = "gp3"
    encrypted   = true
  }

  metadata_options {
    http_tokens = "required"
  }

  user_data_replace_on_change = false
  user_data = templatefile("${path.module}/../cloud-init.sh.tftpl", {
    data_devices = "/dev/disk/by-id/nvme-Amazon_Elastic_Block_Store_${replace(aws_ebs_volume.data.id, "-", "")} /dev/xvdf /dev/sdf"
    source_repo  = var.source_repo
    source_ref   = var.source_ref
    env_file     = local.env_file
  })

  tags = { Name = var.name }
}

resource "aws_volume_attachment" "data" {
  device_name = "/dev/sdf"
  volume_id   = aws_ebs_volume.data.id
  instance_id = aws_instance.polis.id
}

resource "aws_eip_association" "polis" {
  allocation_id = aws_eip.polis.id
  instance_id   = aws_instance.polis.id
}

resource "aws_route53_record" "polis" {
  count   = var.route53_zone_id != "" && var.domain != "" ? 1 : 0
  zone_id = var.route53_zone_id
  name    = var.domain
  type    = "A"
  ttl     = 300
  records = [aws_eip.polis.public_ip]
}
