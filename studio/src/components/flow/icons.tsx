import { Bot, Brain, Flag, LogIn, Scale, Split, UserCheck, Users, Wrench, type LucideIcon } from "lucide-react";
import type { NodeType } from "@/lib/types";
import { NODE_META } from "@/lib/flow-meta";
import { cn } from "@/components/ui";

export const NODE_ICON: Record<NodeType, LucideIcon> = {
  input: LogIn,
  agent: Bot,
  swarm: Users,
  router: Split,
  tool: Wrench,
  memory: Brain,
  rule: Scale,
  approval: UserCheck,
  output: Flag,
};

/** The coloured square with a node type's icon. */
export function NodeTypeTile({ type, size = 32, className }: { type: NodeType; size?: number; className?: string }) {
  const Icon = NODE_ICON[type];
  return (
    <span aria-hidden className={cn("inline-flex shrink-0 items-center justify-center rounded-lg", NODE_META[type].tile, className)}
          style={{ width: size, height: size }}>
      <Icon style={{ width: size * 0.55, height: size * 0.55 }} strokeWidth={2} />
    </span>
  );
}
