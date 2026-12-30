// Deployment planner for the setup wizard. Pure functions, no network:
// the wizard runs before any backend exists. STUB: the deploy engineer fills
// this in; keep these exported names and types.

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

export const TARGETS: DeployTargetInfo[] = [];

export function planDeployment(input: DeployPlanInput): DeployPlan {
  void input;
  return { files: [], steps: [], backendUrl: "", token: "" };
}
