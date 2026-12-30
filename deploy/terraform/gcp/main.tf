# Polis Studio on Google Cloud: one Compute Engine VM running Docker Compose,
# a persistent data disk, a static IP, and optionally a Cloud Storage bucket
# (used through its S3-compatible XML API with an HMAC key). See README.md.

terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.0"
    }
  }
}

provider "google" {
  project = var.project
  region  = var.region
}

locals {
  sizes = {
    small  = { machine_type = "e2-standard-2", disk_gb = 50, shards = 16 }
    medium = { machine_type = "e2-standard-4", disk_gb = 200, shards = 64 }
    large  = { machine_type = "n2-standard-16", disk_gb = 500, shards = 256 }
  }
  size         = local.sizes[var.size]
  machine_type = var.machine_type != "" ? var.machine_type : local.size.machine_type
  zone         = var.zone != "" ? var.zone : "${var.region}-a"
  use_tls      = var.domain != "" && var.tls
  use_gcs      = var.bucket != ""
  host         = var.domain != "" ? var.domain : google_compute_address.polis.address
  backend_url  = local.use_tls ? "https://${var.domain}" : "http://${local.host}:8080"
  studio_url   = local.use_tls ? "https://${var.domain}" : "http://${local.host}:3000"
  origins      = join(",", distinct(compact([var.allowed_origin, local.studio_url])))

  env_file = join("\n", compact([
    "POLIS_STUDIO_TOKEN=${var.studio_token}",
    "POLIS_VAULT_KEY=${var.vault_key}",
    "POLIS_STUDIO_ORIGINS=${local.origins}",
    "POLIS_ENGRAM_SHARDS=${local.size.shards}",
    "POLIS_DEPLOY_MODE=cloud",
    "POLIS_DEPLOY_TARGET=gcp",
    "POLIS_DATA_HOST=/srv/polis-data/polis",
    local.use_gcs ? "POLIS_ENGRAM_URL=s3://${var.bucket}/engram?endpoint=https://storage.googleapis.com&region=auto" : "",
    local.use_gcs ? "AWS_ACCESS_KEY_ID=${google_storage_hmac_key.engram[0].access_id}" : "",
    local.use_gcs ? "AWS_SECRET_ACCESS_KEY=${google_storage_hmac_key.engram[0].secret}" : "",
    local.use_tls ? "COMPOSE_PROFILES=tls" : "",
    local.use_tls ? "POLIS_DOMAIN=${var.domain}" : "",
    local.use_tls ? "POLIS_BIND=127.0.0.1" : "",
  ]))
}

resource "google_compute_address" "polis" {
  name   = "${var.name}-ip"
  region = var.region
}

resource "google_compute_disk" "data" {
  name = "${var.name}-data"
  type = "pd-balanced"
  zone = local.zone
  size = local.size.disk_gb
}

resource "google_compute_firewall" "web" {
  name          = "${var.name}-web"
  network       = "default"
  target_tags   = ["${var.name}-web"]
  source_ranges = var.allowed_cidrs
  allow {
    protocol = "tcp"
    ports    = local.use_tls ? ["443"] : ["8080", "3000"]
  }
}

# Let's Encrypt validates over port 80 from anywhere.
resource "google_compute_firewall" "acme" {
  count         = local.use_tls ? 1 : 0
  name          = "${var.name}-acme"
  network       = "default"
  target_tags   = ["${var.name}-web"]
  source_ranges = ["0.0.0.0/0"]
  allow {
    protocol = "tcp"
    ports    = ["80"]
  }
}

resource "google_compute_firewall" "ssh" {
  count         = var.ssh_cidr != "" ? 1 : 0
  name          = "${var.name}-ssh"
  network       = "default"
  target_tags   = ["${var.name}-web"]
  source_ranges = [var.ssh_cidr]
  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}

# --- Optional Cloud Storage bucket with an HMAC key ---------------------------

resource "google_service_account" "engram" {
  count        = local.use_gcs ? 1 : 0
  account_id   = "${var.name}-engram"
  display_name = "Polis Engram storage"
}

resource "google_storage_bucket" "engram" {
  count                       = local.use_gcs ? 1 : 0
  name                        = var.bucket
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
}

resource "google_storage_bucket_iam_member" "engram" {
  count  = local.use_gcs ? 1 : 0
  bucket = google_storage_bucket.engram[0].name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.engram[0].email}"
}

resource "google_storage_hmac_key" "engram" {
  count                 = local.use_gcs ? 1 : 0
  service_account_email = google_service_account.engram[0].email
}

# --- Server -----------------------------------------------------------------

resource "google_compute_instance" "polis" {
  name         = var.name
  machine_type = local.machine_type
  zone         = local.zone
  tags         = ["${var.name}-web"]

  boot_disk {
    initialize_params {
      image = "ubuntu-os-cloud/ubuntu-2404-lts-amd64"
      size  = 40
    }
  }

  attached_disk {
    source      = google_compute_disk.data.id
    device_name = "polis-data"
  }

  network_interface {
    network = "default"
    access_config {
      nat_ip = google_compute_address.polis.address
    }
  }

  shielded_instance_config {
    enable_secure_boot = true
  }

  # Runs on every boot; the script is written to be repeatable.
  metadata_startup_script = templatefile("${path.module}/../cloud-init.sh.tftpl", {
    data_devices = "/dev/disk/by-id/google-polis-data"
    source_repo  = var.source_repo
    source_ref   = var.source_ref
    env_file     = local.env_file
  })

  depends_on = [google_storage_bucket_iam_member.engram]
}
