output "backend_url" {
  description = "Enter this in the Polis Studio setup wizard."
  value       = local.backend_url
}

output "studio_url" {
  description = "The web app served by this server."
  value       = local.studio_url
}

output "public_ip" {
  description = "Point your domain's DNS A record here."
  value       = google_compute_address.polis.address
}

output "setup_log" {
  description = "Where to look if the backend does not come up (on the server)."
  value       = "sudo tail -f /var/log/polis-setup.log"
}
