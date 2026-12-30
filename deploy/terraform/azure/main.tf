# Polis Studio on Azure: one Linux VM running Docker Compose, a managed data
# disk for state and agent memory, and a static public IP. Optionally MinIO on
# the same VM as an S3-compatible store. See README.md.

terraform {
  required_version = ">= 1.5"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = ">= 3.80"
    }
    tls = {
      source  = "hashicorp/tls"
      version = ">= 4.0"
    }
  }
}

provider "azurerm" {
  features {}
}

locals {
  sizes = {
    small  = { vm_size = "Standard_D2s_v5", disk_gb = 64, shards = 16 }
    medium = { vm_size = "Standard_D4s_v5", disk_gb = 256, shards = 64 }
    large  = { vm_size = "Standard_D16s_v5", disk_gb = 512, shards = 256 }
  }
  size      = local.sizes[var.size]
  vm_size   = var.vm_size != "" ? var.vm_size : local.size.vm_size
  dns_name  = var.dns_label != "" ? "${var.dns_label}.${var.location}.cloudapp.azure.com" : ""
  domain    = var.domain != "" ? var.domain : local.dns_name
  use_tls   = local.domain != "" && var.tls
  use_minio = var.storage == "minio"
  host      = local.domain != "" ? local.domain : azurerm_public_ip.polis.ip_address
  ssh_key   = var.ssh_public_key != "" ? var.ssh_public_key : tls_private_key.ssh[0].public_key_openssh

  backend_url = local.use_tls ? "https://${local.domain}" : "http://${local.host}:8080"
  studio_url  = local.use_tls ? "https://${local.domain}" : "http://${local.host}:3000"
  origins     = join(",", distinct(compact([var.allowed_origin, local.studio_url])))
  profiles    = join(",", compact([local.use_minio ? "s3" : "", local.use_tls ? "tls" : ""]))

  env_file = join("\n", compact([
    "POLIS_STUDIO_TOKEN=${var.studio_token}",
    "POLIS_VAULT_KEY=${var.vault_key}",
    "POLIS_STUDIO_ORIGINS=${local.origins}",
    "POLIS_ENGRAM_SHARDS=${local.size.shards}",
    "POLIS_DEPLOY_MODE=cloud",
    "POLIS_DEPLOY_TARGET=azure",
    "POLIS_DATA_HOST=/srv/polis-data/polis",
    local.use_minio ? "POLIS_ENGRAM_URL=s3://polis-engram/engram?endpoint=http://minio:9000&region=us-east-1" : "",
    local.use_minio ? "POLIS_MINIO_HOST=/srv/polis-data/minio" : "",
    local.use_minio ? "MINIO_ROOT_USER=polis" : "",
    local.use_minio ? "MINIO_ROOT_PASSWORD=${var.minio_password}" : "",
    local.use_minio ? "AWS_ACCESS_KEY_ID=polis" : "",
    local.use_minio ? "AWS_SECRET_ACCESS_KEY=${var.minio_password}" : "",
    local.profiles != "" ? "COMPOSE_PROFILES=${local.profiles}" : "",
    local.use_tls ? "POLIS_DOMAIN=${local.domain}" : "",
    local.use_tls ? "POLIS_BIND=127.0.0.1" : "",
  ]))
}

resource "tls_private_key" "ssh" {
  count     = var.ssh_public_key == "" ? 1 : 0
  algorithm = "ED25519"
}

resource "azurerm_resource_group" "polis" {
  name     = var.name
  location = var.location
}

resource "azurerm_virtual_network" "polis" {
  name                = "${var.name}-vnet"
  location            = azurerm_resource_group.polis.location
  resource_group_name = azurerm_resource_group.polis.name
  address_space       = ["10.42.0.0/16"]
}

resource "azurerm_subnet" "polis" {
  name                 = "${var.name}-subnet"
  resource_group_name  = azurerm_resource_group.polis.name
  virtual_network_name = azurerm_virtual_network.polis.name
  address_prefixes     = ["10.42.1.0/24"]
}

resource "azurerm_public_ip" "polis" {
  name                = "${var.name}-ip"
  location            = azurerm_resource_group.polis.location
  resource_group_name = azurerm_resource_group.polis.name
  allocation_method   = "Static"
  sku                 = "Standard"
  domain_name_label   = var.dns_label != "" ? var.dns_label : null
}

resource "azurerm_network_security_group" "polis" {
  name                = "${var.name}-nsg"
  location            = azurerm_resource_group.polis.location
  resource_group_name = azurerm_resource_group.polis.name

  security_rule {
    name                       = "web"
    priority                   = 100
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_ranges    = local.use_tls ? ["443"] : ["8080", "3000"]
    source_address_prefixes    = var.allowed_cidrs
    destination_address_prefix = "*"
  }

  dynamic "security_rule" {
    for_each = local.use_tls ? [80] : []
    content {
      name                       = "acme-http"
      priority                   = 110
      direction                  = "Inbound"
      access                     = "Allow"
      protocol                   = "Tcp"
      source_port_range          = "*"
      destination_port_range     = "80"
      source_address_prefix      = "*"
      destination_address_prefix = "*"
    }
  }

  dynamic "security_rule" {
    for_each = var.ssh_cidr != "" ? [var.ssh_cidr] : []
    content {
      name                       = "ssh"
      priority                   = 120
      direction                  = "Inbound"
      access                     = "Allow"
      protocol                   = "Tcp"
      source_port_range          = "*"
      destination_port_range     = "22"
      source_address_prefix      = security_rule.value
      destination_address_prefix = "*"
    }
  }
}

resource "azurerm_network_interface" "polis" {
  name                = "${var.name}-nic"
  location            = azurerm_resource_group.polis.location
  resource_group_name = azurerm_resource_group.polis.name

  ip_configuration {
    name                          = "primary"
    subnet_id                     = azurerm_subnet.polis.id
    private_ip_address_allocation = "Dynamic"
    public_ip_address_id          = azurerm_public_ip.polis.id
  }
}

resource "azurerm_network_interface_security_group_association" "polis" {
  network_interface_id      = azurerm_network_interface.polis.id
  network_security_group_id = azurerm_network_security_group.polis.id
}

resource "azurerm_managed_disk" "data" {
  name                 = "${var.name}-data"
  location             = azurerm_resource_group.polis.location
  resource_group_name  = azurerm_resource_group.polis.name
  storage_account_type = "Premium_LRS"
  create_option        = "Empty"
  disk_size_gb         = local.size.disk_gb
}

resource "azurerm_linux_virtual_machine" "polis" {
  name                  = var.name
  location              = azurerm_resource_group.polis.location
  resource_group_name   = azurerm_resource_group.polis.name
  size                  = local.vm_size
  admin_username        = var.admin_username
  network_interface_ids = [azurerm_network_interface.polis.id]

  admin_ssh_key {
    username   = var.admin_username
    public_key = local.ssh_key
  }

  os_disk {
    caching              = "ReadWrite"
    storage_account_type = "Premium_LRS"
    disk_size_gb         = 64
  }

  source_image_reference {
    publisher = "Canonical"
    offer     = "ubuntu-24_04-lts"
    sku       = "server"
    version   = "latest"
  }

  # Runs once on first boot.
  custom_data = base64encode(templatefile("${path.module}/../cloud-init.sh.tftpl", {
    data_devices = "/dev/disk/azure/data/by-lun/0 /dev/disk/azure/scsi1/lun0"
    source_repo  = var.source_repo
    source_ref   = var.source_ref
    env_file     = local.env_file
  }))

  lifecycle {
    precondition {
      condition     = var.storage != "minio" || length(var.minio_password) >= 8
      error_message = "storage = minio needs minio_password (at least 8 characters)."
    }
  }
}

resource "azurerm_virtual_machine_data_disk_attachment" "data" {
  managed_disk_id    = azurerm_managed_disk.data.id
  virtual_machine_id = azurerm_linux_virtual_machine.polis.id
  lun                = 0
  caching            = "None"
}
