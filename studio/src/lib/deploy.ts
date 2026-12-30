// Deployment planner for the setup wizard. Pure functions, no network:
// the wizard runs before any backend exists. It renders the same files that
// live in deploy/ (docker-compose.yml, .env, Helm values, Terraform tfvars),
// filled in with a freshly generated access token and vault key.
//
// Only erasable TypeScript syntax and no imports, so Node can run this file
// directly (node --experimental-strip-types) for studio/scripts/check-deploy.mjs.

export type DeployMode = "cloud" | "onprem" | "local";
export type DeployTarget = "aws" | "gcp" | "azure" | "kubernetes" | "docker" | "bare-metal" | "local";
export type StorageKind = "local" | "s3" | "gcs" | "azure-blob" | "minio";

export interface DeployTargetInfo {
  id: DeployTarget;
  mode: DeployMode;
  name: string;
  logo?: string; // file in /providers/ when one fits (aws-color.svg, google-color.svg, azure-color.svg)
  summary: string;
  storage: StorageKind[]; // memory storage options for this target, first is the default
  regions?: string[];
}

export interface DeployPlanInput {
  target: DeployTarget;
  region?: string;
  size: "small" | "medium" | "large"; // roughly 100 / 1,000 / 10,000 concurrent agents
  storage: StorageKind;
  bucket?: string;
  domain?: string; // public or internal host name for the backend
  tls: boolean;
  allowedOrigin: string; // where this Studio app is served, for CORS
}

export interface DeployFile {
  path: string;
  content: string;
  language: "yaml" | "hcl" | "dockerfile" | "bash" | "env" | "json" | "text";
}

export interface DeployPlan {
  files: DeployFile[];
  steps: { title: string; command?: string; note?: string }[];
  backendUrl: string; // what the wizard should try once deployed
  token: string; // generated access token the backend will accept
}

/** Returns `length` random bytes. The default uses crypto.getRandomValues. */
export type RandomBytes = (length: number) => Uint8Array;

type Step = { title: string; command?: string; note?: string };

/** Where the servers clone Polis from (the default of the Terraform source_repo variable). */
export const SOURCE_REPO = "https://github.com/arav7781/polis-harness.git";

/** Placeholder registry for Kubernetes images; the user replaces it. */
export const IMAGE_REGISTRY = "registry.example.com/polis";

export const APP_VERSION = "0.3.0";

export const SIZES = {
  small: { agents: 100, shards: 16, label: "Small", detail: "about 100 agents at once" },
  medium: { agents: 1000, shards: 64, label: "Medium", detail: "about 1,000 agents at once" },
  large: { agents: 10000, shards: 256, label: "Large", detail: "about 10,000 agents at once" },
} as const;

export const STORAGE_LABELS: Record<StorageKind, string> = {
  local: "Local disk",
  s3: "Amazon S3 (or any S3-compatible store)",
  gcs: "Google Cloud Storage",
  "azure-blob": "Azure Blob (not supported: no S3 API)",
  minio: "MinIO",
};

export const TARGETS: DeployTargetInfo[] = [
  {
    id: "aws",
    mode: "cloud",
    name: "Amazon Web Services",
    logo: "aws-color.svg",
    summary:
      "One EC2 server in your AWS account running Docker Compose, with an encrypted EBS disk and optionally an S3 bucket for agent memory. Applied with Terraform.",
    storage: ["local", "s3"],
    regions: ["us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-south-1", "ap-southeast-1", "ap-northeast-1"],
  },
  {
    id: "gcp",
    mode: "cloud",
    name: "Google Cloud",
    logo: "google-color.svg",
    summary:
      "One Compute Engine VM in your project running Docker Compose, with a persistent disk and optionally a Cloud Storage bucket (through its S3-compatible API). Applied with Terraform.",
    storage: ["local", "gcs"],
    regions: ["us-central1", "us-east1", "europe-west1", "europe-west3", "asia-south1", "asia-southeast1", "asia-northeast1"],
  },
  {
    id: "azure",
    mode: "cloud",
    name: "Microsoft Azure",
    logo: "azure-color.svg",
    summary:
      "One Linux VM in your subscription running Docker Compose, with a managed disk for state and memory; MinIO on the VM is optional. Azure Blob has no S3 API, so it is not used. Applied with Terraform.",
    storage: ["local", "minio"],
    regions: ["eastus", "westus2", "westeurope", "northeurope", "centralindia", "southeastasia", "japaneast"],
  },
  {
    id: "kubernetes",
    mode: "cloud",
    name: "Kubernetes",
    summary:
      "Any Kubernetes cluster, managed (EKS, GKE, AKS) or your own on-prem cluster. Installed with the Helm chart in deploy/helm/polis; you build and push the two images to your registry.",
    storage: ["local", "s3", "gcs", "minio"],
  },
  {
    id: "docker",
    mode: "onprem",
    name: "A server with Docker",
    summary:
      "Any Linux server or VM that already runs Docker, in your data center or any cloud. Starts the backend and the web app with Docker Compose.",
    storage: ["local", "minio", "s3"],
  },
  {
    id: "bare-metal",
    mode: "onprem",
    name: "A Linux server",
    summary:
      "A bare-metal or virtual Linux server without Docker yet. The install script shows what it will install, asks first, then starts Polis with Docker Compose.",
    storage: ["local", "minio", "s3"],
  },
  {
    id: "local",
    mode: "local",
    name: "This computer",
    summary:
      "Try Polis on your own machine with Docker Compose or plain Python. Nothing leaves this computer except calls to the model providers you connect.",
    storage: ["local"],
  },
];

// ---------------------------------------------------------------------------
// Random values

function defaultRandom(length: number): Uint8Array {
  const bytes = new Uint8Array(length);
  globalThis.crypto.getRandomValues(bytes);
  return bytes;
}

/** A deterministic RandomBytes for tests and previews (mulberry32). Not for real secrets. */
export function seededRandom(seed: number): RandomBytes {
  let state = seed >>> 0;
  return (length: number) => {
    const out = new Uint8Array(length);
    for (let i = 0; i < length; i++) {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      out[i] = ((t ^ (t >>> 14)) >>> 0) & 0xff;
    }
    return out;
  };
}

const B64URL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/** base64url of bytes; with pad, "=" padding as Python's urlsafe_b64encode writes it. */
export function base64url(bytes: Uint8Array, pad = false): string {
  let out = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
    const n = (b0 << 16) | (b1 << 8) | b2;
    out += B64URL[(n >> 18) & 63] + B64URL[(n >> 12) & 63];
    out += i + 1 < bytes.length ? B64URL[(n >> 6) & 63] : pad ? "=" : "";
    out += i + 2 < bytes.length ? B64URL[n & 63] : pad ? "=" : "";
  }
  return out;
}

function hex(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) out += bytes[i].toString(16).padStart(2, "0");
  return out;
}

// ---------------------------------------------------------------------------
// The compose file, identical to deploy/docker-compose.yml (checked by
// studio/scripts/check-deploy.mjs). Edit both together.

export const COMPOSE_FILE = `# Polis Studio: backend + web app, with optional MinIO (profile "s3") and an
# HTTPS front door with automatic certificates (profile "tls", Caddy).
# Settings come from deploy/.env (copy .env.example). Run from the repo root:
#   docker compose -f deploy/docker-compose.yml up -d --build
# Turn on profiles with COMPOSE_PROFILES in deploy/.env, e.g. COMPOSE_PROFILES=s3,tls
# (profile s3 needs MINIO_ROOT_PASSWORD, at least 8 characters; tls needs POLIS_DOMAIN)
name: polis

services:
  backend:
    build:
      context: ..
      dockerfile: deploy/backend.Dockerfile
    image: \${POLIS_BACKEND_IMAGE:-polis-backend:local}
    restart: unless-stopped
    environment:
      POLIS_STUDIO_TOKEN: \${POLIS_STUDIO_TOKEN:?set POLIS_STUDIO_TOKEN in deploy/.env}
      POLIS_VAULT_KEY: \${POLIS_VAULT_KEY:?set POLIS_VAULT_KEY in deploy/.env}
      POLIS_STUDIO_ORIGINS: \${POLIS_STUDIO_ORIGINS:-http://localhost:3000}
      POLIS_DATA_DIR: /data
      POLIS_ENGRAM_URL: \${POLIS_ENGRAM_URL:-/data/engram}
      POLIS_ENGRAM_SHARDS: \${POLIS_ENGRAM_SHARDS:-16}
      POLIS_DEPLOY_MODE: \${POLIS_DEPLOY_MODE:-onprem}
      POLIS_DEPLOY_TARGET: \${POLIS_DEPLOY_TARGET:-docker}
      AWS_ACCESS_KEY_ID: \${AWS_ACCESS_KEY_ID:-}
      AWS_SECRET_ACCESS_KEY: \${AWS_SECRET_ACCESS_KEY:-}
    volumes:
      - \${POLIS_DATA_HOST:-polis-data}:/data
    ports:
      - "\${POLIS_BIND:-0.0.0.0}:\${POLIS_BACKEND_PORT:-8080}:8080"
    depends_on:
      minio-init:
        condition: service_completed_successfully
        required: false
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=4)"]
      interval: 30s
      timeout: 5s
      start_period: 20s
      retries: 3

  studio:
    build:
      context: ..
      dockerfile: deploy/studio.Dockerfile
    image: \${POLIS_STUDIO_IMAGE:-polis-studio:local}
    restart: unless-stopped
    ports:
      - "\${POLIS_BIND:-0.0.0.0}:\${POLIS_STUDIO_PORT:-3000}:3000"
    healthcheck:
      test: ["CMD", "node", "-e", "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.status<500?0:1)).catch(()=>process.exit(1))"]
      interval: 30s
      timeout: 5s
      start_period: 15s
      retries: 3

  minio:
    profiles: ["s3"]
    image: \${POLIS_MINIO_IMAGE:-minio/minio:latest}
    restart: unless-stopped
    command: ["server", "/data", "--console-address", ":9001"]
    environment:
      MINIO_ROOT_USER: \${MINIO_ROOT_USER:-polis}
      MINIO_ROOT_PASSWORD: \${MINIO_ROOT_PASSWORD:-}
    volumes:
      - \${POLIS_MINIO_HOST:-minio-data}:/data
    ports:
      - "127.0.0.1:9001:9001"
    healthcheck:
      test: ["CMD", "mc", "ready", "local"]
      interval: 15s
      timeout: 5s
      retries: 10

  minio-init:
    profiles: ["s3"]
    image: \${POLIS_MINIO_IMAGE:-minio/minio:latest}
    restart: "no"
    depends_on:
      minio:
        condition: service_healthy
    environment:
      MINIO_ROOT_USER: \${MINIO_ROOT_USER:-polis}
      MINIO_ROOT_PASSWORD: \${MINIO_ROOT_PASSWORD:-}
      POLIS_MINIO_BUCKET: \${POLIS_MINIO_BUCKET:-polis-engram}
    entrypoint: ["/bin/sh", "-c", "mc alias set local http://minio:9000 \\"$$MINIO_ROOT_USER\\" \\"$$MINIO_ROOT_PASSWORD\\" && mc mb --ignore-existing \\"local/$$POLIS_MINIO_BUCKET\\""]

  caddy:
    profiles: ["tls"]
    image: caddy:2
    restart: unless-stopped
    environment:
      POLIS_DOMAIN: \${POLIS_DOMAIN:-}
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./Caddyfile:/etc/caddy/Caddyfile:ro
      - caddy-data:/data
      - caddy-config:/config
    depends_on:
      - backend
      - studio

volumes:
  polis-data:
  minio-data:
  caddy-data:
  caddy-config:
`;

// ---------------------------------------------------------------------------
// Helpers

/** "https://Polis.Example.com/x" -> "polis.example.com". Keeps letters, digits, dots, dashes. */
function cleanHost(value: string | undefined): string {
  let v = (value || "").trim().toLowerCase();
  v = v.replace(/^[a-z]+:\/\//, "");
  v = v.split("/")[0].split("?")[0].split("#")[0];
  v = v.replace(/:\d+$/, "");
  return /^[a-z0-9]([a-z0-9.-]*[a-z0-9])?$/.test(v) ? v : "";
}

/** A web origin like "https://studio.example.com" (scheme, host, optional port), or "". */
function cleanOrigin(value: string | undefined): string {
  const v = (value || "").trim().replace(/\/+$/, "");
  const m = /^(https?):\/\/([A-Za-z0-9.-]+)(:\d{1,5})?$/.exec(v);
  return m ? `${m[1]}://${m[2].toLowerCase()}${m[3] || ""}` : "";
}

/** Bucket names: lowercase letters, digits, dots, dashes; 3-63 characters. */
function cleanBucket(value: string | undefined): string {
  const v = (value || "").trim().toLowerCase().replace(/[^a-z0-9.-]/g, "-").replace(/^[-.]+|[-.]+$/g, "");
  return v.length >= 3 && v.length <= 63 ? v : "";
}

function cleanRegion(value: string | undefined): string {
  const v = (value || "").trim().toLowerCase();
  return /^[a-z0-9-]{2,40}$/.test(v) ? v : "";
}

function q(value: string): string {
  return JSON.stringify(value); // valid as a YAML double-quoted string and as an HCL string
}

function unique(values: string[]): string[] {
  const out: string[] = [];
  for (const v of values) if (v && !out.includes(v)) out.push(v);
  return out;
}

function envFile(header: string[], vars: [string, string][]): string {
  const lines = header.map((h) => `# ${h}`);
  for (const [k, v] of vars) lines.push(`${k}=${v}`);
  return lines.join("\n") + "\n";
}

function step(title: string, command?: string, note?: string): Step {
  const out: Step = { title };
  if (command) out.command = command;
  if (note) out.note = note;
  return out;
}

const CLONE = `git clone ${SOURCE_REPO} && cd polis-harness`;
const PRIVATE_NOTE = "Keep this file private: it holds the access token and the key-vault key.";

// ---------------------------------------------------------------------------

interface Secrets {
  token: string;
  vaultKey: string;
  minioPassword: string;
  suffix: string;
}

function makeSecrets(rand: RandomBytes): Secrets {
  // Always drawn in this order, so a seeded rand gives the same plan every time.
  const token = base64url(rand(32)); // 43 characters, no padding
  const vaultKey = base64url(rand(32), true); // 44 characters, the form Python's urlsafe_b64encode writes
  const minioPassword = base64url(rand(24));
  const suffix = hex(rand(3));
  return { token, vaultKey, minioPassword, suffix };
}

interface Ctx {
  info: DeployTargetInfo;
  sizeName: "small" | "medium" | "large";
  shards: number;
  secrets: Secrets;
  storage: StorageKind;
  region: string;
  domain: string;
  dnsLabel: string;
  tls: boolean;
  origin: string;
  bucket: string;
  backendUrl: string;
}

export function planDeployment(input: DeployPlanInput, rand: RandomBytes = defaultRandom): DeployPlan {
  const info = TARGETS.find((t) => t.id === input.target);
  if (!info) throw new Error(`Unknown deployment target: ${String(input.target)}`);
  const sizeName = input.size in SIZES ? input.size : "small";
  const secrets = makeSecrets(rand);
  const notes: Step[] = [];

  let storage: StorageKind = input.storage;
  if (!info.storage.includes(storage)) {
    const fallback = info.storage[0];
    notes.push(
      step(
        `Memory will use ${STORAGE_LABELS[fallback].toLowerCase()}`,
        undefined,
        storage === "azure-blob"
          ? "Azure Blob Storage has no S3-compatible API, so Polis cannot use it directly. Memory goes on the server's managed disk instead (or pick MinIO)."
          : `${STORAGE_LABELS[storage] || String(storage)} is not offered for ${info.name}, so memory uses ${STORAGE_LABELS[fallback].toLowerCase()}.`,
      ),
    );
    storage = fallback;
  }

  const asked = cleanRegion(input.region);
  const region = info.regions ? asked || info.regions[0] : asked;
  let domain = info.id === "local" ? "" : cleanHost(input.domain);
  let dnsLabel = "";
  if (info.id === "azure" && input.tls && !domain) {
    // Azure gives a free name <label>.<region>.cloudapp.azure.com, so HTTPS works without your own domain.
    dnsLabel = `polis-${secrets.suffix}`;
    domain = `${dnsLabel}.${region}.cloudapp.azure.com`;
  }
  const tls = input.tls && domain !== "";
  const origin = cleanOrigin(input.allowedOrigin) || "http://localhost:3000";
  const bucket = cleanBucket(input.bucket) || `polis-engram-${secrets.suffix}`;

  let backendUrl: string;
  if (info.id === "local") backendUrl = "http://localhost:8080";
  else if (tls) backendUrl = `https://${domain}`;
  else if (info.id === "kubernetes" && !domain) backendUrl = "http://localhost:8080"; // through kubectl port-forward
  else backendUrl = `http://${domain || "<server-address>"}:8080`;

  const ctx: Ctx = {
    info, sizeName, shards: SIZES[sizeName].shards, secrets, storage, region, domain, dnsLabel, tls, origin, bucket, backendUrl,
  };
  let plan: { files: DeployFile[]; steps: Step[] };
  if (info.id === "aws" || info.id === "gcp" || info.id === "azure") plan = planTerraform(ctx);
  else if (info.id === "kubernetes") plan = planKubernetes(ctx);
  else plan = planCompose(ctx);

  const steps = [...notes, ...plan.steps];
  if (origin.startsWith("https://") && backendUrl.startsWith("http://") && !backendUrl.startsWith("http://localhost")) {
    steps.push(
      step(
        "Use HTTPS for the backend",
        undefined,
        "This web app is opened over HTTPS, and browsers block calls from an HTTPS page to a plain-HTTP backend. Add a domain and turn on TLS, or open the web app over HTTP on a private network.",
      ),
    );
  }
  steps.push(
    step(
      "Connect this web app",
      undefined,
      `When the backend answers at ${backendUrl}, the wizard connects with the generated access token. Keep the token: it is also in the generated files.`,
    ),
  );
  return { files: plan.files, steps, backendUrl, token: secrets.token };
}

/** POLIS_ENGRAM_URL and keys for an S3-compatible store chosen in the wizard. */
function engramStore(ctx: Ctx, minioEndpoint: string): { url: string; keyId: string; secret: string } | null {
  const { storage, bucket, region, secrets } = ctx;
  if (storage === "s3") {
    return {
      url: `s3://${bucket}/engram?region=${region || "us-east-1"}`,
      keyId: "REPLACE_WITH_ACCESS_KEY_ID",
      secret: "REPLACE_WITH_SECRET_ACCESS_KEY",
    };
  }
  if (storage === "gcs") {
    return {
      url: `s3://${bucket}/engram?endpoint=https://storage.googleapis.com&region=auto`,
      keyId: "REPLACE_WITH_HMAC_ACCESS_ID",
      secret: "REPLACE_WITH_HMAC_SECRET",
    };
  }
  if (storage === "minio") {
    return { url: `s3://${bucket}/engram?endpoint=${minioEndpoint}&region=us-east-1`, keyId: "polis", secret: secrets.minioPassword };
  }
  return null;
}

// --- Docker Compose: local, docker, bare-metal --------------------------------

function planCompose(ctx: Ctx): { files: DeployFile[]; steps: Step[] } {
  const { info, secrets, storage, tls, domain, origin, backendUrl } = ctx;
  const isLocal = info.id === "local";
  const vars: [string, string][] = [
    ["POLIS_STUDIO_TOKEN", secrets.token],
    ["POLIS_VAULT_KEY", secrets.vaultKey],
    ["POLIS_STUDIO_ORIGINS", unique([origin, tls ? `https://${domain}` : "", isLocal ? "http://localhost:3000" : ""]).join(",")],
    ["POLIS_ENGRAM_SHARDS", String(ctx.shards)],
    ["POLIS_DEPLOY_MODE", info.mode],
    ["POLIS_DEPLOY_TARGET", info.id],
  ];
  if (info.id === "bare-metal") vars.push(["POLIS_DATA_HOST", "/var/lib/polis"]);
  const store = engramStore(ctx, "http://minio:9000");
  if (store) vars.push(["POLIS_ENGRAM_URL", store.url], ["AWS_ACCESS_KEY_ID", store.keyId], ["AWS_SECRET_ACCESS_KEY", store.secret]);
  const profiles: string[] = [];
  if (storage === "minio") {
    profiles.push("s3");
    vars.push(["MINIO_ROOT_USER", "polis"], ["MINIO_ROOT_PASSWORD", secrets.minioPassword], ["POLIS_MINIO_BUCKET", ctx.bucket]);
    if (info.id === "bare-metal") vars.push(["POLIS_MINIO_HOST", "/var/lib/polis-minio"]);
  }
  if (tls) {
    profiles.push("tls");
    vars.push(["POLIS_DOMAIN", domain], ["POLIS_BIND", "127.0.0.1"]);
  } else if (isLocal) {
    vars.push(["POLIS_BIND", "127.0.0.1"]);
  }
  if (profiles.length) vars.push(["COMPOSE_PROFILES", profiles.join(",")]);

  const files: DeployFile[] = [
    {
      path: "deploy/.env",
      language: "env",
      content: envFile([`Polis Studio settings for ${info.name}, generated by the setup wizard.`, PRIVATE_NOTE], vars),
    },
    { path: "deploy/docker-compose.yml", language: "yaml", content: COMPOSE_FILE },
  ];

  const steps: Step[] = [
    step(
      isLocal ? "Get the Polis code" : "Get the Polis code onto the server",
      CLONE,
      "Skip this if you already have the code. Run the next commands from the polis-harness folder.",
    ),
    step("Save the settings file", "chmod 600 deploy/.env", "Save deploy/.env from the files above into the deploy folder (the compose file is already there)."),
  ];
  if (store && storage !== "minio") {
    steps.push(
      step(
        "Fill in the storage keys",
        undefined,
        storage === "gcs"
          ? "Replace the AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY placeholders in deploy/.env with an HMAC key for the bucket (Cloud Storage settings, Interoperability)."
          : "Replace the AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY placeholders in deploy/.env with a key that can use the bucket. For a store other than AWS, add &endpoint=https://your-store to POLIS_ENGRAM_URL.",
      ),
    );
  }
  if (isLocal) {
    steps.push(step("Start Polis with Docker", "docker compose -f deploy/docker-compose.yml up --build", "Backend on http://localhost:8080, web app on http://localhost:3000."));
    steps.push(
      step(
        "Or start the backend without Docker",
        'pip install -e ".[studio]" && set -a && . deploy/.env && set +a && POLIS_DATA_DIR=./.polis-data python -m polis.studio.server --host 127.0.0.1 --port 8080',
        "Needs Python 3.11 or newer. Run the web app with: cd studio && npm install && npm run dev",
      ),
    );
  } else if (info.id === "bare-metal") {
    steps.push(
      step(
        "Run the installer",
        "sudo bash deploy/onprem/install.sh",
        "It checks for Docker and, if it is missing, shows what it will install and asks before installing. Then it starts Polis with your deploy/.env.",
      ),
    );
  } else {
    steps.push(step("Start Polis", "docker compose -f deploy/docker-compose.yml up -d --build", "The first build takes several minutes."));
  }
  if (tls) {
    steps.push(
      step(
        `Point ${domain} at the server`,
        undefined,
        "Create a DNS A record for the domain with the server's public IP, and open ports 80 and 443. The certificate is issued automatically once the name resolves.",
      ),
    );
  } else if (!isLocal) {
    steps.push(
      step(
        "Open the ports",
        undefined,
        "Allow ports 8080 (backend) and 3000 (web app) from the networks that should reach Polis. Without TLS the token travels unencrypted, so keep this on a private network.",
      ),
    );
  }
  steps.push(
    step(
      "Check the backend",
      `curl -fsS ${backendUrl}/api/health`,
      backendUrl.includes("<server-address>") ? "Replace <server-address> with the server's IP address or host name." : undefined,
    ),
  );
  return { files, steps };
}

// --- Terraform: aws, gcp, azure ---------------------------------------------

function hclLines(vars: [string, string | boolean][]): string {
  const width = Math.max(...vars.map(([k]) => k.length));
  return vars.map(([k, v]) => `${k.padEnd(width)} = ${typeof v === "boolean" ? String(v) : q(v)}`).join("\n");
}

function planTerraform(ctx: Ctx): { files: DeployFile[]; steps: Step[] } {
  const { info, sizeName, secrets, storage, region, domain, dnsLabel, tls, origin, bucket } = ctx;
  const cloud = info.id === "gcp" ? "gcp" : info.id === "azure" ? "azure" : "aws";
  const dir = `deploy/terraform/${cloud}`;
  const vars: [string, string | boolean][] = [];
  if (cloud === "gcp") vars.push(["project", "your-gcp-project-id"]);
  vars.push([cloud === "azure" ? "location" : "region", region], ["size", sizeName]);
  if (cloud === "azure") {
    vars.push(["storage", storage === "minio" ? "minio" : "local"]);
    if (storage === "minio") vars.push(["minio_password", secrets.minioPassword]);
    if (dnsLabel) vars.push(["dns_label", dnsLabel]);
    else vars.push(["domain", domain]);
  } else {
    vars.push(["domain", domain]);
    if ((cloud === "aws" && storage === "s3") || (cloud === "gcp" && storage === "gcs")) vars.push(["bucket", bucket]);
  }
  vars.push(["tls", tls], ["allowed_origin", origin], ["studio_token", secrets.token], ["vault_key", secrets.vaultKey]);

  const header = [
    `# Polis Studio on ${info.name}, generated by the setup wizard.`,
    `# Save as ${dir}/terraform.tfvars. ${PRIVATE_NOTE}`,
    "# Every setting is described in variables.tf next to this file.",
  ];
  if (cloud === "gcp") header.push("# Replace your-gcp-project-id with your project ID.");
  const files: DeployFile[] = [
    { path: `${dir}/terraform.tfvars`, language: "hcl", content: header.join("\n") + "\n" + hclLines(vars) + "\n" },
  ];

  const signIn =
    cloud === "aws"
      ? step("Sign in to AWS", "aws configure", "Needs the AWS CLI and Terraform 1.5 or newer. Any sign-in that sets up credentials works (for example aws sso login).")
      : cloud === "gcp"
        ? step(
            "Sign in to Google Cloud",
            "gcloud auth application-default login && gcloud services enable compute.googleapis.com storage.googleapis.com",
            "Needs the gcloud CLI and Terraform 1.5 or newer. Choose the project first with gcloud config set project <id>.",
          )
        : step("Sign in to Azure", "az login", "Needs the Azure CLI and Terraform 1.5 or newer. With several subscriptions, choose one with az account set --subscription <id>.");

  const steps: Step[] = [
    step("Get the Polis code", CLONE, "Skip this if you already have it."),
    signIn,
    step(
      "Save the settings file",
      `chmod 600 ${dir}/terraform.tfvars`,
      `Save terraform.tfvars from the files above into ${dir}.${cloud === "gcp" ? " Put your project ID in it." : ""}`,
    ),
    step(
      `Create the server in your ${info.name} account`,
      `cd ${dir} && terraform init && terraform apply`,
      "Terraform lists everything it will create and asks before creating it. Your cloud account is billed for the server, disk and storage.",
    ),
  ];
  if (tls && !dnsLabel) {
    steps.push(
      step(
        `Point ${domain} at the server`,
        "terraform output public_ip",
        cloud === "aws"
          ? "Create a DNS A record for the domain with this IP (or set route53_zone_id in terraform.tfvars to have Terraform do it). The certificate is issued automatically once the name resolves."
          : "Create a DNS A record for the domain with this IP. The certificate is issued automatically once the name resolves.",
      ),
    );
  }
  steps.push(
    step(
      "Wait for the first boot",
      "terraform output backend_url",
      "The server installs Docker and builds Polis on first boot, which takes about 10 minutes. This prints the address the wizard checks.",
    ),
  );
  return { files, steps };
}

// --- Kubernetes: Helm -------------------------------------------------------

function planKubernetes(ctx: Ctx): { files: DeployFile[]; steps: Step[] } {
  const { sizeName, secrets, storage, domain, tls, origin } = ctx;
  const store = engramStore(ctx, "http://minio.minio.svc.cluster.local:9000");
  const lines = [
    "# Polis Studio Helm values, generated by the setup wizard.",
    `# ${PRIVATE_NOTE}`,
    "# Defaults and descriptions: deploy/helm/polis/values.yaml",
    `size: ${sizeName}`,
    "backend:",
    "  image:",
    `    repository: ${q(`${IMAGE_REGISTRY}/polis-backend`)}`,
    `    tag: ${q(APP_VERSION)}`,
    "studio:",
    "  image:",
    `    repository: ${q(`${IMAGE_REGISTRY}/polis-studio`)}`,
    `    tag: ${q(APP_VERSION)}`,
    "secrets:",
    `  token: ${q(secrets.token)}`,
    `  vaultKey: ${q(secrets.vaultKey)}`,
  ];
  if (store) lines.push(`  s3AccessKeyId: ${q(store.keyId)}`, `  s3SecretAccessKey: ${q(store.secret)}`);
  lines.push(
    "config:",
    `  origins: ${q(unique([origin, domain ? `${tls ? "https" : "http"}://${domain}` : ""]).join(","))}`,
    "  deployMode: cloud",
    "  deployTarget: kubernetes",
    "storage:",
    `  kind: ${store ? "s3" : "local"}`,
    `  engramUrl: ${q(store ? store.url : "")}`,
    "ingress:",
    `  enabled: ${domain ? "true" : "false"}`,
    `  host: ${q(domain)}`,
    "  tls:",
    `    enabled: ${tls ? "true" : "false"}`,
  );
  const files: DeployFile[] = [{ path: "deploy/helm/polis-values.yaml", language: "yaml", content: lines.join("\n") + "\n" }];

  const reg = IMAGE_REGISTRY;
  const steps: Step[] = [
    step("Get the Polis code", CLONE, "Skip this if you already have it."),
    step(
      "Build the two images and push them to your registry",
      [
        `docker build -f deploy/backend.Dockerfile -t ${reg}/polis-backend:${APP_VERSION} .`,
        `docker build -f deploy/studio.Dockerfile -t ${reg}/polis-studio:${APP_VERSION} .`,
        `docker push ${reg}/polis-backend:${APP_VERSION}`,
        `docker push ${reg}/polis-studio:${APP_VERSION}`,
      ].join(" && "),
      `Replace ${reg} with a registry your cluster can pull from (ECR, Artifact Registry, ACR, Harbor...), here and in polis-values.yaml.`,
    ),
  ];
  if (store && storage !== "minio") {
    steps.push(
      step(
        "Fill in the storage keys",
        undefined,
        storage === "gcs"
          ? "Replace the s3AccessKeyId and s3SecretAccessKey placeholders in polis-values.yaml with an HMAC key for the bucket."
          : "Replace the s3AccessKeyId and s3SecretAccessKey placeholders in polis-values.yaml with a key that can use the bucket. For a store other than AWS, add &endpoint=https://your-store to engramUrl.",
      ),
    );
  } else if (storage === "minio") {
    steps.push(
      step(
        "Check the MinIO address",
        undefined,
        "engramUrl points at a MinIO service named minio in namespace minio, with user polis and the generated password. Change it to your MinIO's address and credentials, and create the bucket.",
      ),
    );
  }
  steps.push(
    step(
      "Install with Helm",
      "helm upgrade --install polis deploy/helm/polis -n polis --create-namespace -f deploy/helm/polis-values.yaml",
      "Save polis-values.yaml from the files above into deploy/helm first.",
    ),
  );
  if (domain) {
    steps.push(
      step(
        `Point ${domain} at your ingress`,
        "kubectl -n polis get ingress polis",
        tls
          ? "Create a DNS record for the domain with the ingress address. The chart asks cert-manager (ClusterIssuer letsencrypt) for the certificate, so cert-manager and an ingress controller must be installed."
          : "Create a DNS record for the domain with the ingress address. Without TLS, keep this on a private network.",
      ),
    );
  }
  steps.push(step("Check the pods", "kubectl -n polis get pods"));
  if (!domain) {
    steps.push(
      step(
        "Reach the backend from this computer",
        "kubectl -n polis port-forward svc/polis-backend 8080:8080",
        "No domain was given, so there is no ingress. Keep this running while you use the web app, or add a domain later.",
      ),
    );
  }
  return { files, steps };
}
