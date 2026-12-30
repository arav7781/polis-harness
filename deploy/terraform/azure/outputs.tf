output "backend_url" {
  description = "Enter this in the Polis Studio setup wizard."
  value       = local.backend_url
}

output "studio_url" {
  description = "The web app served by this server."
  value       = local.studio_url
}

output "public_ip" {
  description = "Point your domain's DNS A record here (not needed with dns_label)."
  value       = azurerm_public_ip.polis.ip_address
}

output "ssh_private_key" {
  description = "Generated SSH private key for the admin user (only when ssh_public_key was empty)."
  value       = var.ssh_public_key == "" ? tls_private_key.ssh[0].private_key_openssh : ""
  sensitive   = true
}

output "setup_log" {
  description = "Where to look if the backend does not come up (on the server)."
  value       = "sudo tail -f /var/log/polis-setup.log"
}
