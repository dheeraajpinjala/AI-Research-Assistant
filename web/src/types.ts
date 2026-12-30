// Shapes of the agent's LangGraph state, mirroring research_agent/lead.py.

export interface Paper {
  ref: string;
  title: string;
  authors: string[];
  year: number | null;
  abstract: string | null;
  venue: string | null;
  citations: number;
  doi: string | null;
  url: string | null;
  source: string;
  relevance: number;
  found_by: string[];
  excluded: boolean;
}

export interface Todo {
  content: string;
  status: "pending" | "in_progress" | "completed";
}

export interface CitationCheck {
  cited: string[];
  unknown_refs: string[];
  excluded_refs_cited: string[];
  uncited_refs: string[];
  grounding_rate: number;
  coverage_rate: number;
}

export interface Critique {
  coverage: number;
  grounding: number;
  synthesis: number;
  critical_depth: number;
  structure: number;
  issues: string[];
  missing_topics: string[];
  verdict: "accept" | "revise" | "research_more";
  mean_score: number;
  citation_check: CitationCheck;
}

export interface Theme {
  title: string;
  summary: string;
  refs: string[];
}

export interface Analysis {
  themes: Theme[];
  contradictions: string[];
  methodology: string[];
  trends: string[];
  limitations: string[];
  gaps: string[];
}

export interface ToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
}

export interface ChatMessage {
  id?: string;
  type: "human" | "ai" | "tool" | "system";
  content: string | Array<{ type: string; text?: string }>;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
  name?: string;
  status?: "success" | "error";
}

export interface ResearchState {
  messages: ChatMessage[];
  topic: string;
  papers: Record<string, Paper>;
  todos?: Todo[];
  analysis?: Analysis;
  draft?: string;
  critique?: Critique;
  verification?: Verification | null;
  notice?: string; // why the server declined to start the review (daily limit)
}

// The claim check's result for each cited sentence (research_agent/grounding.py).
export type SentenceStatus = "supported" | "revised" | "partly" | "not_supported" | "unchecked";

export interface CheckedSentence {
  text: string;
  refs: string[];
  status: SentenceStatus;
  reason: string;
  original?: string;
}

export interface Verification {
  sentences: CheckedSentence[];
  counts: Record<SentenceStatus, number>;
  deleted?: number;
  demo?: boolean;
}

// Human-in-the-loop interrupt raised before write_review.
export interface ActionRequest {
  name: string;
  args: { instructions?: string; [k: string]: unknown };
  description?: string;
}

export interface HITLRequest {
  action_requests: ActionRequest[];
  review_configs: { action_name: string; allowed_decisions: string[] }[];
}

export type Decision =
  | { type: "approve" }
  | { type: "reject"; message: string }
  | { type: "edit"; edited_action: { name: string; args: Record<string, unknown> } };

// Custom stream events emitted by the tools (see _emit in lead.py).
export interface AgentEvent {
  agent: "search" | "analyst" | "writer" | "critic";
  event: "started" | "finished" | "source";
  question?: string;
  source?: string;
  query?: string;
  count?: number;
  kept?: number;
  sources?: string[];
  at: number;
}

export type Mode = "live" | "demo";

export interface SavedThread {
  id: string;
  topic: string;
  mode: Mode;
  createdAt: number;
}
