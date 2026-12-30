variable "region" {
  description = "AWS region, e.g. us-east-1 or ap-south-1."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Name prefix for the resources this creates."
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

variable "instance_type" {
  description = "EC2 instance type. Empty = picked from size."
  type        = string
  default     = ""
}

variable "domain" {
  description = "Host name for the backend, e.g. polis.example.com. Empty = use the server's IP address."
  type        = string
  default     = ""
}

variable "tls" {
  description = "Serve HTTPS with an automatic Let's Encrypt certificate (needs domain, and DNS pointing at the server)."
  type        = bool
  default     = true
}

variable "route53_zone_id" {
  description = "Optional Route 53 hosted zone ID; when set, an A record for domain is created."
  type        = string
  default     = ""
}

variable "bucket" {
  description = "S3 bucket for agent memory (Engram). Empty = keep memory on the server's EBS data disk."
  type        = string
  default     = ""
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
  description = "Network allowed to SSH in (port 22), e.g. 203.0.113.4/32. Empty = no SSH."
  type        = string
  default     = ""
}

variable "ssh_key_name" {
  description = "Existing EC2 key pair name for SSH. Empty = none."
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
