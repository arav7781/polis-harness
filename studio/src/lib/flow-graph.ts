// Converting between the Studio Flow shape and React Flow's nodes and edges.
import type { Edge, Node } from "@xyflow/react";
import type { Flow, FlowEdge, FlowNode, NodeType } from "./types";
import { NODE_META } from "./flow-meta";

export type NodeData = { label: string; config: Record<string, unknown> };
export type BNode = Node<NodeData, NodeType>;
export type BEdge = Edge;

export const NODE_W = 248;

export function edgeId(source: string, sourceHandle: string | null | undefined, target: string, targetHandle?: string | null) {
  return `e_${source}_${sourceHandle || "out"}_${target}${targetHandle ? `_${targetHandle}` : ""}`;
}

export function nodeAriaLabel(type: string, label: string) {
  return `${NODE_META[type as NodeType]?.title ?? "Step"} step: ${label || "untitled"}`;
}

export function toRFNode(n: FlowNode): BNode {
  return {
    id: n.id,
    type: (n.type in NODE_META ? n.type : "agent") as NodeType,
    position: { x: n.position?.x ?? 0, y: n.position?.y ?? 0 },
    data: { label: n.label, config: n.config ?? {} },
    ariaLabel: nodeAriaLabel(n.type, n.label),
    deletable: true,
  };
}

export function toRFEdge(e: FlowEdge, routerIds: Set<string>): BEdge {
  return {
    id: e.id,
    source: e.source,
    target: e.target,
    sourceHandle: e.source_handle ?? null,
    targetHandle: e.target_handle ?? null,
    label: routerIds.has(e.source) && e.source_handle ? e.source_handle : undefined,
  };
}

export function flowToRF(flow: Pick<Flow, "nodes" | "edges">): { nodes: BNode[]; edges: BEdge[] } {
  const routers = new Set(flow.nodes.filter((n) => n.type === "router").map((n) => n.id));
  return { nodes: flow.nodes.map(toRFNode), edges: flow.edges.map((e) => toRFEdge(e, routers)) };
}

export function rfToFlowParts(nodes: BNode[], edges: BEdge[]): Pick<Flow, "nodes" | "edges"> {
  return {
    nodes: nodes.map((n) => ({
      id: n.id,
      type: n.type as NodeType,
      label: n.data.label,
      position: { x: Math.round(n.position.x), y: Math.round(n.position.y) },
      config: n.data.config,
    })),
    edges: edges.map((e) => ({
      id: e.id,
      source: e.source,
      target: e.target,
      source_handle: e.sourceHandle ?? null,
      target_handle: e.targetHandle ?? null,
    })),
  };
}
