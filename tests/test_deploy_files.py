"""Static checks for the deployment files in deploy/ and the setup wizard's
planner (studio/src/lib/deploy.ts). Nothing here talks to Docker, a cloud or a
cluster: those tools are not available in CI, so the files are checked for
structure, consistency and the safety properties we promise (non-root
containers, health checks, asking before installing Docker...)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
STUDIO = ROOT / "studio"
CLOUDS = ("aws", "gcp", "azure")

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - PyYAML is optional
    yaml = None


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def documented_env_vars() -> set[str]:
    """Variable names in the tables of deploy/README.md (first column, in backticks)."""
    names: set[str] = set()
    for line in read(DEPLOY / "README.md").splitlines():
        if line.startswith("| `"):
            first = line.split("|")[1]
            names.update(re.findall(r"`([A-Z][A-Z0-9_]+)`", first))
    return names


def load_yaml(text: str):
    if yaml is not None:
        return yaml.safe_load(text)
    pytest.skip("PyYAML not installed")


# --- Dockerfiles ---------------------------------------------------------------

@pytest.mark.parametrize("name", ["backend.Dockerfile", "studio.Dockerfile"])
def test_dockerfile_runs_as_non_root_with_healthcheck(name):
    text = read(DEPLOY / name)
    users = re.findall(r"^USER\s+(\S+)", text, re.M)
    assert users, f"{name} has no USER"
    final_user = users[-1].split(":")[0]
    assert final_user not in ("root", "0"), f"{name} runs as root"
    # The final USER must come after the last FROM (it applies to the image that runs).
    assert text.rfind("\nUSER ") > text.rfind("\nFROM ")
    assert re.search(r"^HEALTHCHECK\s", text, re.M), f"{name} has no HEALTHCHECK"
    assert re.search(r"^EXPOSE\s+\d+", text, re.M)
    assert re.search(r"^CMD\s+\[", text, re.M), "CMD should use the exec form"
    # Each Dockerfile has its own ignore file so the build context stays small.
    assert (DEPLOY / f"{name}.dockerignore").exists()


def test_backend_dockerfile_details():
    text = read(DEPLOY / "backend.Dockerfile")
    assert text.startswith("# syntax=docker/dockerfile:1")
    assert re.search(r"^FROM python:3\.13-slim", text, re.M)
    assert '".[studio]"' in text and "fastapi" in text and "uvicorn" in text
    assert 'VOLUME ["/data"]' in text
    assert "EXPOSE 8080" in text
    assert "/api/health" in text
    assert '"polis.studio.server", "--host", "0.0.0.0", "--port", "8080"' in text


def test_studio_dockerfile_details():
    text = read(DEPLOY / "studio.Dockerfile")
    assert len(re.findall(r"^FROM node:22", text, re.M)) >= 2, "multi-stage Node 22 build"
    assert ".next/standalone" in text and ".next/static" in text
    assert '"node", "server.js"' in text
    assert "EXPOSE 3000" in text
    assert 'output: "standalone"' in read(STUDIO / "next.config.ts")
    ignore = read(DEPLOY / "studio.Dockerfile.dockerignore")
    assert "studio/node_modules" in ignore


# --- Docker Compose --------------------------------------------------------------

def compose_vars(text: str) -> set[str]:
    return set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)", text))


def test_compose_structure():
    data = load_yaml(read(DEPLOY / "docker-compose.yml"))
    services = data["services"]
    assert {"backend", "studio", "minio", "minio-init", "caddy"} <= set(services)
    assert services["minio"]["profiles"] == ["s3"]
    assert services["minio-init"]["profiles"] == ["s3"]
    assert services["caddy"]["profiles"] == ["tls"]
    assert "profiles" not in services["backend"] and "profiles" not in services["studio"]
    for name in ("backend", "studio", "minio"):
        assert services[name].get("healthcheck", {}).get("test"), f"{name} has no healthcheck"
    assert services["backend"]["build"]["dockerfile"] == "deploy/backend.Dockerfile"
    assert services["studio"]["build"]["dockerfile"] == "deploy/studio.Dockerfile"
    assert any(str(v).endswith(":/data") for v in services["backend"]["volumes"])
    assert services["backend"]["depends_on"]["minio-init"]["required"] is False
    for vol in ("polis-data", "minio-data", "caddy-data", "caddy-config"):
        assert vol in data["volumes"]
    env = services["backend"]["environment"]
    for key in ("POLIS_STUDIO_TOKEN", "POLIS_VAULT_KEY", "POLIS_STUDIO_ORIGINS", "POLIS_DATA_DIR",
                "POLIS_ENGRAM_URL", "POLIS_ENGRAM_SHARDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        assert key in env


def test_compose_required_vars_only_on_backend():
    # Compose interpolates the whole file, also services in inactive profiles,
    # so ":?" (required) may only guard values every setup needs.
    text = read(DEPLOY / "docker-compose.yml")
    required = set(re.findall(r"\$\{([A-Z0-9_]+):\?", text))
    assert required == {"POLIS_STUDIO_TOKEN", "POLIS_VAULT_KEY"}


def test_compose_and_env_example_are_documented():
    documented = documented_env_vars()
    used = compose_vars(read(DEPLOY / "docker-compose.yml"))
    example = set(re.findall(r"^([A-Z][A-Z0-9_]*)=", read(DEPLOY / ".env.example"), re.M))
    assert used - documented == set(), f"undocumented in deploy/README.md: {used - documented}"
    assert example - documented == set(), f"undocumented in deploy/README.md: {example - documented}"
    assert used <= example | {"POLIS_DATA_DIR"}, f"missing from .env.example: {used - example}"


def test_required_backend_settings_documented():
    documented = documented_env_vars()
    for name in ("POLIS_STUDIO_TOKEN", "POLIS_STUDIO_ORIGINS", "POLIS_DATA_DIR", "POLIS_VAULT_KEY",
                 "POLIS_ENGRAM_URL", "POLIS_ENGRAM_SHARDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        assert name in documented, name


def test_caddyfile_routes_api_to_backend():
    text = read(DEPLOY / "Caddyfile")
    assert "{$POLIS_DOMAIN}" in text
    assert "reverse_proxy backend:8080" in text and "reverse_proxy studio:3000" in text
    assert text.count("{") == text.count("}")


# --- Helm chart --------------------------------------------------------------------

HELM = DEPLOY / "helm" / "polis"
TEMPLATES = HELM / "templates"


def test_helm_chart_and_values_parse():
    chart = load_yaml(read(HELM / "Chart.yaml"))
    assert chart["apiVersion"] == "v2" and chart["name"] == "polis"
    values = load_yaml(read(HELM / "values.yaml"))
    assert set(values["sizes"]) == {"small", "medium", "large"}
    shards = [values["sizes"][s]["shards"] for s in ("small", "medium", "large")]
    assert shards == sorted(shards) and shards[0] == 16
    for s in values["sizes"].values():
        assert {"requests", "limits"} <= set(s["backend"])
    assert values["storage"]["kind"] == "local"
    assert values["studio"]["autoscaling"]["enabled"] is True


def test_helm_templates_present():
    names = {p.name for p in TEMPLATES.iterdir()}
    for need in ("_helpers.tpl", "backend.yaml", "service.yaml", "ingress.yaml", "secret.yaml",
                 "configmap.yaml", "studio.yaml", "hpa.yaml", "NOTES.txt"):
        assert need in names, need


OPENERS = ("if", "range", "with", "define")


@pytest.mark.parametrize("path", sorted((DEPLOY / "helm" / "polis" / "templates").iterdir()), ids=lambda p: p.name)
def test_helm_template_blocks_balance(path):
    text = read(path)
    actions = re.findall(r"\{\{-?\s*(.*?)\s*-?\}\}", text, re.S)
    assert text.count("{{") == text.count("}}") == len(actions)
    depth = 0
    for action in actions:
        word = action.split()[0] if action.split() else ""
        if word.startswith("/*"):
            continue
        if word in OPENERS:
            depth += 1
        elif word == "end":
            depth -= 1
            assert depth >= 0, f"extra end in {path.name}"
    assert depth == 0, f"unclosed block in {path.name}"
    for include in re.findall(r'include\s+"([a-z.]+)"', text):
        assert f'define "{include}"' in read(TEMPLATES / "_helpers.tpl"), include


def test_helm_backend_switches_kind_and_hpa_targets_studio():
    backend = read(TEMPLATES / "backend.yaml")
    assert 'ternary "StatefulSet" "Deployment" $local' in backend
    assert "volumeClaimTemplates" in backend and "PersistentVolumeClaim" in backend
    assert "runAsNonRoot: true" in backend and "/api/health" in backend
    hpa = read(TEMPLATES / "hpa.yaml")
    assert "autoscaling/v2" in hpa and "-studio" in hpa and "-backend" not in hpa
    ingress = read(TEMPLATES / "ingress.yaml")
    assert "cert-manager.io/cluster-issuer" in ingress and "path: /api" in ingress


def test_helm_env_names_documented():
    documented = documented_env_vars()
    text = read(TEMPLATES / "configmap.yaml") + read(TEMPLATES / "secret.yaml")
    names = set(re.findall(r"^\s+([A-Z][A-Z0-9_]+):", text, re.M))
    assert names, "no env names found"
    assert names - documented == set(), names - documented


def test_helm_values_paths_used_by_templates_exist():
    values = load_yaml(read(HELM / "values.yaml"))
    text = "".join(read(p) for p in TEMPLATES.iterdir())
    for ref in set(re.findall(r"\.Values\.([A-Za-z0-9_.]+)", text)):
        node = values
        for part in ref.split("."):
            assert isinstance(node, dict) and part in node, f".Values.{ref} not in values.yaml"
            node = node[part]


# --- Terraform -----------------------------------------------------------------

def tf_text(cloud: str) -> str:
    return "".join(read(p) for p in sorted((DEPLOY / "terraform" / cloud).glob("*.tf")))


@pytest.mark.parametrize("cloud", CLOUDS)
def test_terraform_files_present(cloud):
    d = DEPLOY / "terraform" / cloud
    for name in ("main.tf", "variables.tf", "outputs.tf", "README.md"):
        assert (d / name).exists(), f"{cloud}/{name}"
    assert 'output "backend_url"' in read(d / "outputs.tf")


@pytest.mark.parametrize("cloud", CLOUDS)
def test_terraform_references_declared_variables_and_locals(cloud):
    text = tf_text(cloud)
    declared = set(re.findall(r'^variable\s+"([a-z0-9_]+)"', text, re.M))
    used = set(re.findall(r"\bvar\.([a-z0-9_]+)", text))
    assert used - declared == set(), f"undeclared: {used - declared}"
    assert declared - used == set(), f"declared but unused: {declared - used}"
    locals_block = re.search(r"^locals \{(.*?)^\}", text, re.M | re.S).group(1)
    defined = set(re.findall(r"^  ([a-z0-9_]+)\s*=", locals_block, re.M))
    used_locals = set(re.findall(r"\blocal\.([a-z0-9_]+)", text))
    assert used_locals - defined == set(), f"undefined locals: {used_locals - defined}"
    for sensitive in ("studio_token", "vault_key"):
        block = re.search(rf'variable "{sensitive}" \{{(.*?)\n\}}', text, re.S).group(1)
        assert "sensitive   = true" in block


@pytest.mark.parametrize("cloud", CLOUDS)
def test_terraform_resource_references_exist(cloud):
    text = tf_text(cloud)
    resources = set(re.findall(r'^resource\s+"([a-z0-9_]+)"\s+"([a-z0-9_]+)"', text, re.M))
    datas = set(re.findall(r'^data\s+"([a-z0-9_]+)"\s+"([a-z0-9_]+)"', text, re.M))
    for kind, name in set(re.findall(r"\b((?:aws|google|azurerm|tls)_[a-z0-9_]+)\.([a-z0-9_]+)\b", text)):
        if (kind, name) in resources:
            continue
        # A resource type mentioned inside a string or a provider block is fine; a real reference must resolve.
        assert not re.search(rf"(?<![\"a-z_.]){kind}\.{name}\.", text), f"{kind}.{name} is not defined"
    for kind, name in set(re.findall(r"\bdata\.([a-z0-9_]+)\.([a-z0-9_]+)", text)):
        assert (kind, name) in datas, f"data.{kind}.{name} is not defined"


@pytest.mark.parametrize("cloud", CLOUDS)
def test_terraform_braces_balance(cloud):
    for path in (DEPLOY / "terraform" / cloud).glob("*.tf"):
        text = read(path)
        assert text.count("{") == text.count("}"), path.name
        assert text.count("(") == text.count(")"), path.name
        assert text.count("[") == text.count("]"), path.name


CLOUD_INIT = DEPLOY / "terraform" / "cloud-init.sh.tftpl"


def test_cloud_init_template_variables_match_callers():
    template = read(CLOUD_INIT)
    placeholders = set(re.findall(r"(?<!\$)\$\{([a-z_]+)\}", template))
    assert placeholders == {"data_devices", "source_repo", "source_ref", "env_file"}
    assert "%{" not in template
    for cloud in CLOUDS:
        call = re.search(r'templatefile\("\$\{path\.module\}/\.\./cloud-init\.sh\.tftpl", \{(.*?)\}\)', tf_text(cloud), re.S)
        assert call, cloud
        keys = set(re.findall(r"^\s+([a-z_]+)\s*=", call.group(1), re.M))
        assert keys == placeholders, (cloud, keys)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_cloud_init_renders_to_valid_bash(tmp_path):
    rendered = read(CLOUD_INIT)
    for key, value in {
        "data_devices": "/dev/disk/by-id/google-polis-data",
        "source_repo": "https://example.com/polis.git",
        "source_ref": "main",
        "env_file": "POLIS_STUDIO_TOKEN=abc\nPOLIS_VAULT_KEY=def=",
    }.items():
        rendered = rendered.replace("${" + key + "}", value)
    rendered = rendered.replace("$${", "${")
    out = tmp_path / "cloud-init.sh"
    out.write_text(rendered)
    subprocess.run(["bash", "-n", str(out)], check=True)
    assert rendered.startswith("#!/bin/bash\n")
    assert "set -euo pipefail" in rendered
    assert "chown 10001:10001" in rendered
    assert "<<'POLIS_ENV'" in rendered, "the env file must be written without shell expansion"


@pytest.mark.parametrize("cloud", CLOUDS)
def test_terraform_env_lines_are_documented(cloud):
    documented = documented_env_vars()
    names = set(re.findall(r'"([A-Z][A-Z0-9_]+)=', tf_text(cloud)))
    assert names and names - documented == set(), names - documented


# --- On-prem installer -----------------------------------------------------------

INSTALL = DEPLOY / "onprem" / "install.sh"


def test_install_script_is_strict_and_asks_first():
    text = read(INSTALL)
    assert text.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in text
    assert os.access(INSTALL, os.X_OK), "install.sh should be executable"
    ask = text.find('confirm "Install Docker now?"')
    install = text.find("curl -fsSL https://get.docker.com | sh\n")
    explain = text.find('echo "    curl -fsSL https://get.docker.com | sh"')
    assert -1 < explain < ask < install, "must say what it will run, then ask, then install"
    assert "/dev/tty" in text and "--yes" in text
    assert "docker compose" in text and "deploy/docker-compose.yml" in text
    # No variable in an rm path.
    assert not re.search(r"\brm\b[^\n]*\$", text)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_install_script_syntax():
    subprocess.run(["bash", "-n", str(INSTALL)], check=True)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_install_script_help_and_bad_option():
    help_out = subprocess.run(["bash", str(INSTALL), "--help"], capture_output=True, text=True)
    assert help_out.returncode == 0 and "install.sh" in help_out.stdout
    bad = subprocess.run(["bash", str(INSTALL), "--nope"], capture_output=True, text=True)
    assert bad.returncode == 2


# --- The web app's planner (studio/src/lib/deploy.ts) ------------------------------

NODE = shutil.which("node")
CHECK = STUDIO / "scripts" / "check-deploy.mjs"


def run_check(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [NODE, "--experimental-strip-types", "--no-warnings", str(CHECK), *args],
        capture_output=True, text=True, timeout=120,
    )


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_planner_checks_pass():
    result = run_check()
    assert result.returncode == 0, result.stderr or result.stdout
    assert "check-deploy: ok" in result.stdout


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_planner_output_is_valid_yaml_and_env():
    result = run_check("--json")
    assert result.returncode == 0, result.stderr
    samples = json.loads(result.stdout)
    targets = {s["input"]["target"] for s in samples}
    assert targets == {"aws", "gcp", "azure", "kubernetes", "docker", "bare-metal", "local"}
    documented = documented_env_vars()
    values = load_yaml(read(HELM / "values.yaml"))

    def check_paths(node, base, where):
        for key, val in node.items():
            assert isinstance(base, dict) and key in base, f"{where}: {key} not in values.yaml"
            if isinstance(val, dict):
                check_paths(val, base[key], f"{where}.{key}")

    for sample in samples:
        for f in sample["plan"]["files"]:
            if f["language"] == "yaml":
                doc = load_yaml(f["content"])
                assert isinstance(doc, dict)
                if f["path"] == "deploy/helm/polis-values.yaml":
                    check_paths(doc, values, "values")
                    assert doc["storage"]["kind"] in ("local", "s3")
            if f["language"] == "env":
                names = set(re.findall(r"^([A-Z][A-Z0-9_]*)=", f["content"], re.M))
                assert names - documented == set(), names - documented


@pytest.mark.skipif(
    NODE is None or not (STUDIO / "node_modules" / "typescript").exists(), reason="typescript not installed"
)
def test_planner_typechecks():
    tsc = STUDIO / "node_modules" / "typescript" / "bin" / "tsc"
    result = subprocess.run(
        [NODE, str(tsc), "--noEmit", "--strict", "--skipLibCheck", "--target", "es2020",
         "--lib", "es2020,dom", "src/lib/deploy.ts"],
        cwd=STUDIO, capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_planner_uses_only_erasable_syntax():
    text = read(STUDIO / "src" / "lib" / "deploy.ts")
    assert not re.search(r"^\s*(export\s+)?(const\s+)?enum\s", text, re.M), "enums are not erasable"
    assert not re.search(r"^\s*(export\s+)?namespace\s", text, re.M), "namespaces are not erasable"
    assert not re.search(r"constructor\s*\(\s*(public|private|protected|readonly)\s", text), "parameter properties"
    assert not re.search(r"^import\s", text, re.M), "deploy.ts must stay import-free"
    for name in ("export type DeployMode", "export type DeployTarget", "export type StorageKind",
                 "export interface DeployTargetInfo", "export interface DeployPlanInput",
                 "export interface DeployFile", "export interface DeployPlan",
                 "export const TARGETS", "export function planDeployment"):
        assert name in text, name
