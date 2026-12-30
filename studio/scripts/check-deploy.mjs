// Checks the setup wizard's deployment planner (src/lib/deploy.ts) without a
// test runner. Run from anywhere:
//   node --experimental-strip-types --no-warnings studio/scripts/check-deploy.mjs
//   node --experimental-strip-types --no-warnings studio/scripts/check-deploy.mjs --json   # print sample plans
// Exits non-zero with a message on the first failure. tests/test_deploy_files.py runs it.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const studio = join(here, "..");
const repo = join(studio, "..");
const { TARGETS, planDeployment, seededRandom, base64url, COMPOSE_FILE, SIZES } = await import("../src/lib/deploy.ts");

const ALL_TARGETS = ["aws", "gcp", "azure", "kubernetes", "docker", "bare-metal", "local"];
const ALL_STORAGE = ["local", "s3", "gcs", "azure-blob", "minio"];
const SIZE_NAMES = ["small", "medium", "large"];
const B64URL_RE = /^[A-Za-z0-9_-]+$/;

function declaredTfVariables(cloud) {
  const text = readFileSync(join(repo, "deploy", "terraform", cloud, "variables.tf"), "utf8");
  return new Set([...text.matchAll(/^variable\s+"([a-z0-9_]+)"/gm)].map((m) => m[1]));
}

function tfvarsKeys(content) {
  return content
    .split("\n")
    .filter((l) => l.trim() && !l.trim().startsWith("#"))
    .map((l) => l.split("=")[0].trim());
}

// --- TARGETS ----------------------------------------------------------------
const ids = TARGETS.map((t) => t.id);
assert.deepEqual([...ids].sort(), [...ALL_TARGETS].sort(), "TARGETS must list every DeployTarget exactly once");
for (const t of TARGETS) {
  assert.ok(["cloud", "onprem", "local"].includes(t.mode), `${t.id}: bad mode`);
  assert.ok(t.name && t.summary.length > 40, `${t.id}: name and summary`);
  assert.ok(t.storage.length > 0, `${t.id}: storage options`);
  assert.ok(!t.storage.includes("azure-blob"), `${t.id}: azure-blob has no S3 API and must not be offered`);
  if (t.logo) assert.ok(existsSync(join(studio, "public", "providers", t.logo)), `${t.id}: logo file ${t.logo} missing`);
}
const byId = Object.fromEntries(TARGETS.map((t) => [t.id, t]));
assert.equal(byId.aws.logo, "aws-color.svg");
assert.equal(byId.gcp.logo, "google-color.svg");
assert.equal(byId.azure.logo, "azure-color.svg");
assert.ok(byId.aws.regions.includes("ap-south-1"));
assert.ok(byId.gcp.regions.includes("asia-south1"));
assert.ok(byId.azure.regions.includes("centralindia"));
assert.equal(byId.local.mode, "local");
assert.equal(byId.docker.mode, "onprem");
assert.equal(byId["bare-metal"].mode, "onprem");
assert.equal(byId.kubernetes.mode, "cloud");
assert.deepEqual(Object.keys(SIZES), SIZE_NAMES);

// --- base64url --------------------------------------------------------------
const sample = new Uint8Array([0xfb, 0xff, 0x00, 0x10, 0x20]);
assert.equal(base64url(sample), Buffer.from(sample).toString("base64url"));
assert.equal(base64url(sample, true), Buffer.from(sample).toString("base64").replace(/\+/g, "-").replace(/\//g, "_"));
for (let n = 0; n < 40; n++) {
  const bytes = seededRandom(n)(n);
  assert.equal(base64url(bytes), Buffer.from(bytes).toString("base64url"), `base64url length ${n}`);
}

// --- compose file is the same as deploy/docker-compose.yml --------------------
const composeOnDisk = readFileSync(join(repo, "deploy", "docker-compose.yml"), "utf8");
assert.equal(COMPOSE_FILE, composeOnDisk, "COMPOSE_FILE in deploy.ts differs from deploy/docker-compose.yml: update both");

// --- planDeployment for every combination -----------------------------------
const tfVars = { aws: declaredTfVariables("aws"), gcp: declaredTfVariables("gcp"), azure: declaredTfVariables("azure") };
const samples = [];
let count = 0;
for (const target of ALL_TARGETS) {
  for (const size of SIZE_NAMES) {
    for (const storage of ALL_STORAGE) {
      for (const [domain, tls] of [["", false], ["", true], ["polis.example.com", false], ["https://Polis.Example.com/", true]]) {
        for (const allowedOrigin of ["http://localhost:3000", "https://studio.example.com/", ""]) {
          const input = { target, size, storage, domain, tls, allowedOrigin, region: undefined, bucket: storage === "s3" ? "my-bucket" : undefined };
          const label = JSON.stringify(input);
          const plan = planDeployment(input, seededRandom(42));
          count++;

          assert.ok(plan.files.length > 0, `${label}: no files`);
          for (const f of plan.files) {
            assert.ok(f.path && !f.path.startsWith("/") && !f.path.includes(".."), `${label}: bad path ${f.path}`);
            assert.ok(f.content.trim().length > 0, `${label}: empty ${f.path}`);
            for (const bad of ["undefined", "NaN", "[object Object]", "null"]) {
              assert.ok(!f.content.includes(bad), `${label}: "${bad}" in ${f.path}`);
            }
            assert.ok(f.content.endsWith("\n"), `${label}: ${f.path} should end with a newline`);
          }
          assert.ok(plan.steps.length >= 3, `${label}: too few steps`);
          for (const s of plan.steps) {
            assert.ok(s.title && s.title.length > 3, `${label}: step without a title`);
            for (const v of [s.title, s.command, s.note]) {
              if (v !== undefined) assert.ok(!/undefined|NaN|\[object Object\]/.test(v), `${label}: bad text in step ${s.title}`);
            }
          }
          assert.equal(plan.token.length, 43, `${label}: token length`);
          assert.match(plan.token, B64URL_RE);
          assert.match(plan.backendUrl, /^https?:\/\/[^\s/]+$/, `${label}: backendUrl ${plan.backendUrl}`);

          const all = plan.files.map((f) => f.content).join("\n");
          assert.ok(all.includes(plan.token), `${label}: token not in files`);
          const vault = /([A-Za-z0-9_-]{43}=)/.exec(all);
          assert.ok(vault, `${label}: no vault key in files`);
          assert.equal(Buffer.from(vault[1], "base64url").length, 32, `${label}: vault key is not 32 bytes`);

          const cleanDomain = domain ? "polis.example.com" : "";
          if (target === "local") assert.equal(plan.backendUrl, "http://localhost:8080");
          else if (tls && cleanDomain) assert.equal(plan.backendUrl, `https://${cleanDomain}`, label);
          else if (target === "azure" && tls) assert.match(plan.backendUrl, /^https:\/\/polis-[0-9a-f]{6}\.eastus\.cloudapp\.azure\.com$/, label);
          else if (target === "kubernetes" && !cleanDomain) assert.equal(plan.backendUrl, "http://localhost:8080");
          else assert.equal(plan.backendUrl, `http://${cleanDomain || "<server-address>"}:8080`, label);

          if (tfVars[target]) {
            const tf = plan.files.find((f) => f.path === `deploy/terraform/${target}/terraform.tfvars`);
            assert.ok(tf, `${label}: no tfvars`);
            for (const key of tfvarsKeys(tf.content)) assert.ok(tfVars[target].has(key), `${label}: tfvars key ${key} is not declared in variables.tf`);
          }
          if (["docker", "bare-metal", "local"].includes(target)) {
            const env = plan.files.find((f) => f.path === "deploy/.env");
            assert.ok(env, `${label}: no .env`);
            assert.ok(plan.files.some((f) => f.path === "deploy/docker-compose.yml"), `${label}: no compose file`);
            for (const line of env.content.split("\n")) {
              if (!line || line.startsWith("#")) continue;
              assert.match(line, /^[A-Z][A-Z0-9_]*=\S+$/, `${label}: bad .env line ${line}`);
            }
            assert.ok(env.content.includes("POLIS_STUDIO_ORIGINS="), label);
          }
          if (target === "kubernetes") assert.ok(plan.files.some((f) => f.path === "deploy/helm/polis-values.yaml"), label);

          // Deterministic for the same seed, different for another seed.
          assert.deepEqual(planDeployment(input, seededRandom(42)), plan, `${label}: not deterministic`);
          assert.notEqual(planDeployment(input, seededRandom(43)).token, plan.token, `${label}: seed ignored`);

          if (size === "medium" && allowedOrigin === "http://localhost:3000" && (storage === byId[target].storage[0] || storage === byId[target].storage[1])) {
            samples.push({ input, plan });
          }
        }
      }
    }
  }
}

// Unsupported storage falls back with an explanation.
const azBlob = planDeployment({ target: "azure", size: "small", storage: "azure-blob", tls: false, allowedOrigin: "http://localhost:3000" }, seededRandom(1));
assert.ok(azBlob.steps[0].note.includes("no S3-compatible API"), "azure-blob should explain the fallback");
assert.ok(azBlob.files[0].content.includes('storage        = "local"'), "azure-blob falls back to local disk");

// The default random source works and gives fresh secrets.
const a = planDeployment({ target: "docker", size: "small", storage: "local", tls: false, allowedOrigin: "" });
const b = planDeployment({ target: "docker", size: "small", storage: "local", tls: false, allowedOrigin: "" });
assert.equal(a.token.length, 43);
assert.notEqual(a.token, b.token, "default random source repeated a token");

// Unknown targets are a programming error.
assert.throws(() => planDeployment({ target: "mars", size: "small", storage: "local", tls: false, allowedOrigin: "" }));

if (process.argv.includes("--json")) {
  process.stdout.write(JSON.stringify(samples));
} else {
  console.log(`check-deploy: ok (${TARGETS.length} targets, ${count} plans)`);
}
