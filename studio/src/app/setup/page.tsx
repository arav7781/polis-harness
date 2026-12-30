import type { Metadata } from "next";
import { SetupWizard } from "@/components/app/setup/SetupWizard";

export const metadata: Metadata = {
  title: "Set up Polis Studio",
  description: "Choose where Polis runs, deploy it, and connect Studio to it.",
};

export default function SetupPage() {
  return <SetupWizard />;
}
