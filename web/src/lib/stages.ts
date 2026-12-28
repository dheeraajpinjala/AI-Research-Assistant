import type { ActivityItem } from "./activity";

export type StageKey = "plan" | "search" | "analyse" | "approve" | "write" | "critique";
export type StageState = "todo" | "active" | "waiting" | "done" | "stopped";

export interface Stage {
  key: StageKey;
  label: string;
  state: StageState;
}

const ORDER: [StageKey, string][] = [
  ["plan", "Plan"],
  ["search", "Search"],
  ["analyse", "Analyse"],
  ["approve", "Approve"],
  ["write", "Write"],
  ["critique", "Critique"],
];

const TOOL_STAGE: Record<string, StageKey> = {
  research: "search",
  list_papers: "search",
  drop_papers: "search",
  analyze_literature: "analyse",
  write_review: "write",
  critique_review: "critique",
};

export interface RunStatus {
  busy: boolean;
  awaiting: boolean;
  hasTodos: boolean;
  failed: boolean;
}

/** Where the run is, as six stages, from the activity timeline. */
export function buildStages(items: ActivityItem[], run: RunStatus): Stage[] {
  const byStage = new Map<StageKey, ActivityItem[]>();
  for (const it of items) {
    const key = it.tool ? TOOL_STAGE[it.tool] : undefined;
    if (key) byStage.set(key, [...(byStage.get(key) ?? []), it]);
  }
  const writes = byStage.get("write") ?? [];

  const stateOf = (key: StageKey): StageState => {
    if (key === "plan") {
      if (run.hasTodos || items.length) return "done";
      return run.busy ? "active" : run.failed ? "stopped" : "todo";
    }
    if (key === "approve") {
      if (run.awaiting) return "waiting";
      return writes.some((w) => w.status === "done" || w.status === "error") ? "done" : "todo";
    }
    const list = (byStage.get(key) ?? []).filter((it) => it.status !== "awaiting");
    if (!list.length) return "todo";
    if (list.some((it) => it.status === "running")) return "active";
    if (list.some((it) => it.status === "done")) return "done";
    if (list.some((it) => it.status === "stopped")) return "stopped";
    return "todo";
  };

  return ORDER.map(([key, label]) => ({ key, label, state: stateOf(key) }));
}

const RUNNING_TEXT: Record<string, string> = {
  research: "Search agents are looking for papers",
  list_papers: "The research lead is reviewing the paper list",
  drop_papers: "The research lead is dropping off-topic papers",
  analyze_literature: "The analyst is finding themes, contradictions and gaps",
  write_review: "The writer is drafting the review",
  critique_review: "The critic is scoring the draft and checking citations",
};

/** One line saying what is happening now. */
export function statusLine(items: ActivityItem[], run: RunStatus & { finished: boolean }): string {
  if (run.awaiting) return "Waiting for you to approve the papers";
  if (run.failed) return "The run stopped";
  if (run.finished) return "Review finished";
  const running = [...items].reverse().find((it) => it.status === "running");
  if (running?.tool && RUNNING_TEXT[running.tool]) return RUNNING_TEXT[running.tool];
  if (run.busy) return items.length ? "The research lead is deciding what to do next" : "The research lead is planning the work";
  return items.length ? "Stopped" : "";
}
