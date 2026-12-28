import type { ChatMessage, Paper, ResearchState, SavedThread, Mode } from "../types";

export const API_URL: string =
  import.meta.env.VITE_LANGGRAPH_API_URL ?? `${window.location.origin}/api`;

export const ASSISTANT: Record<Mode, string> = {
  live: "research_lead",
  demo: "research_lead_demo",
};

export function textOf(content: ChatMessage["content"]): string {
  if (typeof content === "string") return content;
  return content.map((b) => b.text ?? "").join("");
}

export function refNumber(ref: string | undefined): number {
  return Number((ref ?? "P0").slice(1)) || 0;
}

export function allPapers(state: Partial<ResearchState> | undefined): Paper[] {
  return Object.values(state?.papers ?? {}).sort((a, b) => refNumber(a.ref) - refNumber(b.ref));
}

export function activePapers(state: Partial<ResearchState> | undefined): Paper[] {
  return allPapers(state).filter((p) => !p.excluded);
}

export function paperLink(p: Paper): string | undefined {
  return p.doi ? `https://doi.org/${p.doi}` : (p.url ?? undefined);
}

export function authorLine(p: Paper, max = 3): string {
  if (!p.authors?.length) return "Unknown authors";
  const shown = p.authors.slice(0, max).join(", ");
  return p.authors.length > max ? `${shown} et al.` : shown;
}

/** Refs cited in a draft, in numeric order (same rule as papers.check_citations). */
export function citedRefs(draft: string): string[] {
  const refs = new Set<string>();
  for (const m of draft.matchAll(/\[(P\d+)\]/g)) refs.add(m[1]);
  return [...refs].sort((a, b) => refNumber(a) - refNumber(b));
}

/** Markdown file with references appended, like the CLI's saved output. */
export function reviewMarkdown(state: ResearchState): string {
  const byRef = new Map(allPapers(state).map((p) => [p.ref, p]));
  const refs = citedRefs(state.draft ?? "")
    .map((r) => byRef.get(r))
    .filter((p): p is Paper => Boolean(p))
    .map((p) => `- **[${p.ref}]** ${authorLine(p, 6)} (${p.year ?? "n.d."}). *${p.title}*. ${p.venue ?? p.source}. ${paperLink(p) ?? ""}`.trim());
  return `${(state.draft ?? "").trim()}\n\n## References\n\n${refs.join("\n")}\n`;
}

// ── Saved threads (browser storage) ─────────────────────────────────────

const KEY = "research-assistant.threads";

export function loadThreads(): SavedThread[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]");
  } catch {
    return [];
  }
}

export function saveThread(t: SavedThread): SavedThread[] {
  const rest = loadThreads().filter((x) => x.id !== t.id);
  const next = [t, ...rest].slice(0, 30);
  localStorage.setItem(KEY, JSON.stringify(next));
  return next;
}

export function removeThread(id: string): SavedThread[] {
  const next = loadThreads().filter((x) => x.id !== id);
  localStorage.setItem(KEY, JSON.stringify(next));
  return next;
}
