// Where Polis can run, as the wizard shows it. Uses TARGETS from
// src/lib/deploy.ts and falls back to a local copy with the same ids when
// that list is empty (so the wizard works while the planner is in progress).
import { TARGETS, type DeployMode, type DeployTarget, type DeployTargetInfo, type StorageKind } from "@/lib/deploy";

const FALLBACK: DeployTargetInfo[] = [
  { id: "aws", mode: "cloud", name: "Amazon Web Services", logo: "aws-color.svg",
    summary: "Runs in your AWS account. Memory is kept in an S3 bucket you own.",
    storage: ["s3", "local"], regions: ["us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-south-1", "ap-southeast-1"] },
  { id: "gcp", mode: "cloud", name: "Google Cloud", logo: "google-color.svg",
    summary: "Runs in your Google Cloud project. Memory is kept in Cloud Storage.",
    storage: ["gcs", "local"], regions: ["us-central1", "us-east1", "europe-west1", "asia-south1", "asia-southeast1"] },
  { id: "azure", mode: "cloud", name: "Microsoft Azure", logo: "azure-color.svg",
    summary: "Runs in your Azure subscription. Memory is kept on a managed disk.",
    storage: ["azure-blob", "local"], regions: ["eastus", "westus2", "westeurope", "northeurope", "centralindia", "southeastasia"] },
  { id: "kubernetes", mode: "cloud", name: "Kubernetes",
    summary: "Any Kubernetes cluster, managed or your own. We give you a Helm-free manifest.",
    storage: ["minio", "s3", "gcs", "azure-blob", "local"] },
  { id: "docker", mode: "onprem", name: "Docker on a server",
    summary: "One server with Docker. The quickest way to run Polis on your own hardware.",
    storage: ["local", "minio"] },
  { id: "bare-metal", mode: "onprem", name: "Linux server",
    summary: "A plain Linux machine, no containers. Runs as a system service.",
    storage: ["local", "minio"] },
  { id: "local", mode: "local", name: "This computer",
    summary: "For trying Polis out. Nothing leaves your machine.",
    storage: ["local"] },
];

export const USING_FALLBACK_TARGETS = TARGETS.length === 0;

export function allTargets(): DeployTargetInfo[] {
  return TARGETS.length ? TARGETS : FALLBACK;
}

export function targetInfo(id: DeployTarget): DeployTargetInfo {
  return allTargets().find((t) => t.id === id) ?? FALLBACK.find((t) => t.id === id)!;
}

export interface TargetCard {
  key: string; // mode + target, because Kubernetes appears in two groups
  mode: DeployMode;
  target: DeployTarget;
  title: string;
  body: string;
  logo?: string;
}

export interface TargetGroup {
  mode: DeployMode;
  title: string;
  body: string;
  cards: TargetCard[];
}

function card(mode: DeployMode, target: DeployTarget, title?: string, body?: string): TargetCard {
  const t = targetInfo(target);
  return { key: `${mode}:${target}`, mode, target, title: title ?? t.name, body: body ?? t.summary, logo: t.logo };
}

export function targetGroups(): TargetGroup[] {
  return [
    {
      mode: "cloud", title: "Your cloud", body: "Your own cloud account. You keep the data and the bill.",
      cards: [
        card("cloud", "aws", "AWS"),
        card("cloud", "gcp", "Google Cloud"),
        card("cloud", "azure", "Azure"),
        card("cloud", "kubernetes", "Any Kubernetes", "A managed cluster such as EKS, GKE or AKS."),
      ],
    },
    {
      mode: "onprem", title: "On your own servers", body: "Your data center or office. Nothing goes to a cloud.",
      cards: [
        card("onprem", "docker", "Docker on a server"),
        card("onprem", "bare-metal", "Bare metal Linux"),
        card("onprem", "kubernetes", "Your Kubernetes", "A cluster you run yourself, such as k3s, RKE or OpenShift."),
      ],
    },
    {
      mode: "local", title: "Just this computer", body: "For trying it out. You can move to a server later.",
      cards: [card("local", "local", "This computer")],
    },
  ];
}

export const STORAGE_LABEL: Record<StorageKind, { name: string; body: string; bucket?: string }> = {
  local: { name: "Disk on the server", body: "Simple and fast. Back up the data folder yourself." },
  s3: { name: "Amazon S3", body: "Durable storage in your AWS account.", bucket: "S3 bucket name" },
  gcs: { name: "Google Cloud Storage", body: "Durable storage in your Google Cloud project.", bucket: "Bucket name" },
  "azure-blob": { name: "Azure Blob Storage", body: "Durable storage in your Azure subscription.", bucket: "Storage container name" },
  minio: { name: "MinIO", body: "S3-compatible storage you run on your own servers.", bucket: "MinIO bucket name" },
};

export const SIZES = [
  { id: "small" as const, name: "Small", agents: "About 100 agents at once",
    body: "Good for a team getting started. Runs on one modest machine." },
  { id: "medium" as const, name: "Medium", agents: "About 1,000 agents at once",
    body: "For daily work across a few teams. A couple of larger machines." },
  { id: "large" as const, name: "Large", agents: "About 10,000 agents at once",
    body: "For big batch jobs and many teams. Several machines that share the load." },
];
