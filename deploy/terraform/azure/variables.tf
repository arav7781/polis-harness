variable "location" {
  description = "Azure region, e.g. eastus or centralindia."
  type        = string
  default     = "eastus"
}

variable "name" {
  description = "Name prefix for the resources this creates (also the resource group name)."
  type        = string
  default     = "polis"
}

variable "size" {
  description = "small (~100 concurrent agents), medium (~1,000) or large (~10,000)."
  type        = string
  default     = "small"
  validation {
    condition     = contains(["small", "medium", "large"], var.size)
    error_message = "size must be small, medium or large."
  }
}

variable "vm_size" {
  description = "Azure VM size. Empty = picked from size."
  type        = string
  default     = ""
}

variable "storage" {
  description = "Agent memory storage: local (the managed data disk) or minio (MinIO on the same VM, on the data disk). Azure Blob has no S3 API, so it is not offered."
  type        = string
  default     = "local"
  validation {
    condition     = contains(["local", "minio"], var.storage)
    error_message = "storage must be local or minio."
  }
}

variable "minio_password" {
  description = "MinIO root password when storage = minio (at least 8 characters)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "domain" {
  description = "Host name for the backend, e.g. polis.example.com. Empty = dns_label name or the IP address."
  type        = string
  default     = ""
}

variable "dns_label" {
  description = "Optional Azure DNS label: gives the server <label>.<location>.cloudapp.azure.com, usable as domain."
  type        = string
  default     = ""
}

variable "tls" {
  description = "Serve HTTPS with an automatic Let's Encrypt certificate (needs a domain or dns_label)."
  type        = bool
  default     = true
}

variable "studio_token" {
  description = "Access token the web app uses (POLIS_STUDIO_TOKEN)."
  type        = string
  sensitive   = true
}

variable "vault_key" {
  description = "32-byte urlsafe base64 key for the encrypted key vault (POLIS_VAULT_KEY)."
  type        = string
  sensitive   = true
}

variable "allowed_origin" {
  description = "Where the Polis Studio web app is opened from, for CORS. Empty = this server's own web app."
  type        = string
  default     = ""
}

variable "allowed_cidrs" {
  description = "Networks allowed to reach the web ports."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "ssh_cidr" {
  description = "Network allowed to SSH in (port 22). Empty = no SSH rule."
  type        = string
  default     = ""
}

variable "admin_username" {
  description = "Admin user on the VM."
  type        = string
  default     = "polis"
}

variable "ssh_public_key" {
  description = "SSH public key for the admin user. Empty = generate one (its private key is in the Terraform state and the ssh_private_key output)."
  type        = string
  default     = ""
}

variable "source_repo" {
  description = "Git URL the server clones Polis from (must be reachable from the server)."
  type        = string
  default     = "https://github.com/arav7781/polis-harness.git"
}

variable "source_ref" {
  description = "Branch or tag to deploy."
  type        = string
  default     = "main"
}
