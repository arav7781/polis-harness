import type { Metadata } from "next";
import { FlowBuilder } from "@/components/flow/FlowBuilder";

export const metadata: Metadata = { title: "Flow builder · Polis Studio" };

export default async function FlowBuilderPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <FlowBuilder flowId={decodeURIComponent(id)} />;
}
