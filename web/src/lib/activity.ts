import type { AgentEvent, ChatMessage } from "../types";
import { textOf } from "./research";

export type AgentName = "lead" | "search" | "analyst" | "writer" | "critic";

export const AGENTS: Record<AgentName, { label: string }> = {
  lead: { label: "Research Lead" },
  search: { label: "Search" },
  analyst: { label: "Analyst" },
  writer: { label: "Writer" },
  critic: { label: "Critic" },
};

const TOOL_AGENT: Record<string, AgentName> = {
  research: "search",
  analyze_literature: "analyst",
  write_review: "writer",
  critique_review: "critic",
  list_papers: "lead",
  drop_papers: "lead",
};

const TOOL_LABEL: Record<string, string> = {
  research: "Searching",
  analyze_literature: "Analysing the literature",
  write_review: "Writing the review",
  critique_review: "Critiquing the draft",
  list_papers: "Reviewing the paper list",
  drop_papers: "Dropping papers",
};

export type StepStatus = "running" | "done" | "error" | "awaiting" | "stopped";

export interface ActivityItem {
  id: string;
  kind: "tool" | "message";
  tool?: string;
  agent: AgentName;
  title: string;
  detail?: string;
  result?: string;
  status: StepStatus;
  sources?: { source: string; count: number }[];
}

/** Turn the message log (plus live custom events) into a readable timeline. */
export function buildActivity(
  messages: ChatMessage[],
  events: AgentEvent[],
  opts: { isLoading: boolean; awaitingApproval: boolean },
): ActivityItem[] {
  const results = new Map<string, ChatMessage>();
  for (const m of messages) if (m.type === "tool" && m.tool_call_id) results.set(m.tool_call_id, m);

  const items: ActivityItem[] = [];
  for (const m of messages) {
    if (m.type !== "ai") continue;
    for (const call of m.tool_calls ?? []) {
      if (call.name === "write_todos") continue;
      const res = results.get(call.id);
      const agent = TOOL_AGENT[call.name] ?? "lead";
      let status: StepStatus = "running";
      if (res) status = res.status === "error" ? "error" : "done";
      else if (opts.awaitingApproval && call.name === "write_review") status = "awaiting";
      else if (!opts.isLoading) status = "stopped";

      if (call.name === "research") {
        // One call searches several sub-questions in parallel: show a row for each.
        const reply = res ? textOf(res.content) : "";
        researchQuestions(call.args).forEach((q, i) => {
          const sources = events
            .filter((e) => e.event === "source" && e.query === q && e.source)
            .map((e) => ({ source: e.source!, count: e.count ?? 0 }));
          const finished = events.some((e) => e.event === "finished" && e.question === q);
          const line = reply.split("\n").find((l) => l.startsWith(`- '${q}':`));
          items.push({
            id: `${call.id}-${i}`, kind: "tool", tool: call.name, agent, title: TOOL_LABEL.research, detail: q,
            result: line ? line.replace(`- '${q}': `, "") : undefined,
            status: status === "running" && finished ? "done" : status,
            sources: sources.length ? dedupeSources(sources) : undefined,
          });
        });
        continue;
      }
      const instructions = call.name === "write_review" ? String(call.args.instructions ?? "") : undefined;
      items.push({
        id: call.id,
        kind: "tool",
        tool: call.name,
        agent,
        title: TOOL_LABEL[call.name] ?? call.name,
        detail: instructions ?? (call.name === "drop_papers" ? (call.args.refs as string[])?.join(", ") : undefined),
        result: res ? firstLines(textOf(res.content), call.name === "critique_review" ? 1 : 2) : undefined,
        status,
      });
    }
    const text = textOf(m.content).trim();
    if (text && !(m.tool_calls ?? []).length) {
      items.push({ id: m.id ?? `msg-${items.length}`, kind: "message", agent: "lead", title: "Summary", result: text, status: "done" });
    }
  }
  return items;
}

/** Sub-questions of a research call (older runs used one `sub_question` per call). */
export function researchQuestions(args: Record<string, unknown>): string[] {
  if (Array.isArray(args.sub_questions)) return args.sub_questions.map(String);
  return args.sub_question ? [String(args.sub_question)] : [];
}

function firstLines(text: string, n: number): string {
  return text.split("\n").filter(Boolean).slice(0, n).join("\n");
}

function dedupeSources(list: { source: string; count: number }[]) {
  const m = new Map<string, number>();
  for (const s of list) m.set(s.source, Math.max(m.get(s.source) ?? 0, s.count));
  return [...m].map(([source, count]) => ({ source, count }));
}

export const SOURCE_LABEL: Record<string, string> = {
  semantic_scholar: "Semantic Scholar",
  arxiv: "arXiv",
  openalex: "OpenAlex",
  crossref: "Crossref",
  pubmed: "PubMed",
  core: "CORE",
};
