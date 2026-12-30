import type { ChatMessage, Paper, ResearchState, SavedThread, Mode, SentenceStatus, Verification } from "../types";

export const API_URL: string =
  import.meta.env.VITE_LANGGRAPH_API_URL ?? `${window.location.origin}/api`;

/** True when the UI is built to talk to a deployed agent server, not `langgraph dev`. */
export const IS_HOSTED = Boolean(import.meta.env.VITE_LANGGRAPH_API_URL);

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

// XML or HTML tags such as <jats:p>, <i> or </sup>. A lone "<" (as in "< 5%") is left alone.
const TAG_RE = /<\/?[A-Za-z][\w.:-]*(?:\s[^<>]{0,200})?\/?>/g;
// An "Abstract" heading inside the markup, e.g. <jats:title>Abstract</jats:title>.
const LABEL_TAG_RE = /<([\w.:-]*title)>\s*(?:abstract|summary)\s*[:.]?\s*<\/\1>/gi;
const LEADING_LABEL_RE = /^(?:abstract|summary)\s*[:.]?\s+/i;

function decodeEntities(text: string): string {
  if (!text.includes("&")) return text;
  const el = document.createElement("textarea");
  el.innerHTML = text;
  return el.value;
}

/** Strip tags from markdown, keeping its line breaks. */
export function stripTags(text: string): string {
  return text.replace(LABEL_TAG_RE, " ").replace(TAG_RE, " ").replace(/[ \t]{2,}/g, " ").replace(/ +([.,;:])/g, "$1");
}

/** Clean a title or abstract the way papers.clean_text does on the server. */
export function cleanPaperText(text: string | null | undefined): string | null | undefined {
  if (!text) return text;
  return decodeEntities(text.replace(LABEL_TAG_RE, " ").replace(TAG_RE, " ")).split(/\s+/).join(" ").trim().replace(LEADING_LABEL_RE, "") || null;
}

/** Remove markup left in reviews saved before the server cleaned it. Messages are left as they are. */
export function cleanState(state: ResearchState): ResearchState {
  const papers = state.papers && Object.fromEntries(Object.entries(state.papers).map(([k, p]) =>
    [k, { ...p, title: cleanPaperText(p.title) ?? p.title, abstract: cleanPaperText(p.abstract) ?? null }]));
  const v = state.verification;
  const verification = v && { ...v, sentences: v.sentences.map((s) => ({ ...s, text: stripTags(s.text) })) };
  return { ...state, draft: state.draft && stripTags(state.draft), papers, verification } as ResearchState;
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
  return `${(state.draft ?? "").trim()}\n\n## References\n\n${refs.join("\n")}\n${sourceCheckMarkdown(state)}`;
}

export const STATUS_TEXT: Record<SentenceStatus, string> = {
  supported: "Backed by its sources",
  revised: "Rewritten to match its sources",
  partly: "Partly backed",
  not_supported: "Not backed by its sources",
  unchecked: "Not checked",
};

/** Plain-language summary of the claim check, or null when it didn't run. */
export function sourceCheckSummary(v: Verification | null | undefined): string | null {
  if (!v || !v.sentences.length) return null;
  const c = v.counts;
  const total = v.sentences.length;
  const toCheck = c.partly + c.not_supported + c.unchecked;
  const parts = [`${c.supported} of ${total} cited sentences are backed by their sources`];
  if (c.revised) parts.push(`${c.revised} ${c.revised === 1 ? "was" : "were"} rewritten to match the sources`);
  if (v.deleted) parts.push(`${v.deleted} unsupported ${v.deleted === 1 ? "sentence was" : "sentences were"} removed`);
  return `${parts.join("; ")}. ${toCheck ? `Check the ${toCheck} marked below before relying on them.` : "Nothing is marked for checking."}`;
}

function sourceCheckMarkdown(state: ResearchState): string {
  const v = state.verification;
  const summary = sourceCheckSummary(v);
  if (!v || !summary) return "";
  const flagged = v.sentences.filter((s) => s.status === "partly" || s.status === "not_supported" || s.status === "unchecked");
  const lines = flagged.map((s) => `- *${STATUS_TEXT[s.status]}* (${s.refs.join(", ")}): ${s.text}${s.reason ? ` (${s.reason})` : ""}`);
  return `\n## Source check\n\nEach cited sentence was checked against the title and abstract of the papers it cites. ${summary}\n${lines.length ? `\n${lines.join("\n")}\n` : ""}`;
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
  const all = [t, ...loadThreads().filter((x) => x.id !== t.id)];
  const next = all.slice(0, 30);
  all.slice(30).forEach((x) => localStorage.removeItem(COPY_KEY + x.id));
  localStorage.setItem(KEY, JSON.stringify(next));
  return next;
}

export function removeThread(id: string): SavedThread[] {
  const next = loadThreads().filter((x) => x.id !== id);
  localStorage.setItem(KEY, JSON.stringify(next));
  localStorage.removeItem(COPY_KEY + id);
  return next;
}

// ── Saved copies of finished reviews ────────────────────────────────────
// A hosted agent server may keep reviews only in memory and lose them when it
// restarts, so the browser keeps its own copy of each finished review.

const COPY_KEY = "research-assistant.review.";

export function saveReviewCopy(id: string, state: ResearchState): void {
  const copy: ResearchState = {
    messages: [],
    topic: state.topic,
    papers: Object.fromEntries(activePapers(state).map((p) => [p.ref, p])),
    analysis: state.analysis,
    draft: state.draft,
    critique: state.critique,
    verification: state.verification,
  };
  const text = JSON.stringify(copy);
  // When storage is full, drop the oldest copies until this one fits.
  for (;;) {
    try {
      localStorage.setItem(COPY_KEY + id, text);
      return;
    } catch {
      const oldest = loadThreads().reverse().find((t) => t.id !== id && localStorage.getItem(COPY_KEY + t.id));
      if (!oldest) return;
      localStorage.removeItem(COPY_KEY + oldest.id);
    }
  }
}

export function loadReviewCopy(id: string): ResearchState | null {
  try {
    const text = localStorage.getItem(COPY_KEY + id);
    return text ? (JSON.parse(text) as ResearchState) : null;
  } catch {
    return null;
  }
}

export function hasReviewCopy(id: string): boolean {
  return localStorage.getItem(COPY_KEY + id) !== null;
}
