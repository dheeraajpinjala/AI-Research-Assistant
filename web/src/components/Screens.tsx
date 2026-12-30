import { useEffect, useRef, useState } from "react";
import type { ActionRequest, Decision, Mode, Paper, ResearchState, Todo } from "../types";
import type { ActivityItem } from "../lib/activity";
import type { Stage } from "../lib/stages";
import { SourceCheck } from "./SourceCheck";
import { activePapers, authorLine, citedRefs, paperLink } from "../lib/research";
import { ActivityFeed, PlanList } from "./ActivityFeed";
import { AllPapers, ReviewBody, Scores, VERDICT, downloadReview } from "./ReviewView";

const EXAMPLES: { field: string; topic: string; icon: string }[] = [
  { field: "Machine learning", topic: "Graph neural networks for traffic forecasting", icon: "M5 17l4-6 4 3 6-8M5 21h14" },
  { field: "Language models", topic: "Retrieval-augmented generation for reducing LLM hallucination", icon: "M5 5h14v10H9l-4 4z" },
  { field: "Public health", topic: "Microplastics exposure and human health outcomes", icon: "M3 12h4l2-5 4 10 2-5h6" },
];

const MODE_NOTE: Record<Mode, string> = {
  live: "Takes about 5–7 minutes. You'll approve the papers before the review is written.",
  demo: "Demo: real database searches, but no AI model writes the text. Free and quick.",
};

// ── 1. Start ────────────────────────────────────────────────────────────

type StartProps = {
  mode: Mode; offline: boolean; onModeChange: (m: Mode) => void; onStart: (topic: string) => void; onOpenSample?: () => void;
};

export function StartScreen({ mode, offline, onModeChange, onStart, onOpenSample }: StartProps) {
  const [topic, setTopic] = useState("");
  const [error, setError] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);
  const submit = () => {
    const t = topic.trim();
    if (!t) {
      setError("Type a topic first.");
      return;
    }
    onStart(t);
  };
  // The box grows with the text, up to about six lines.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`;
  }, [topic]);

  return (
    <section className="screen start" aria-labelledby="start-heading">
      <div className="hero">
        <span className="hero-mark" aria-hidden>
          <svg viewBox="0 0 32 32"><path d="M9 22l5-12 4 8 2-4 3 8" /></svg>
        </span>
        <h1 id="start-heading">What would you like to research?</h1>
        <p className="hero-sub">AI agents search six academic databases, read the papers and write a literature review with real, checked citations.</p>
      </div>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); submit(); }}>
        <label htmlFor="topic" className="sr-only">Research topic</label>
        <textarea id="topic" ref={box} rows={2} value={topic} autoFocus aria-describedby="topic-error topic-note"
          placeholder="Describe a research topic…"
          onChange={(e) => { setTopic(e.target.value); setError(""); }}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } }} />
        <div className="composer-bar">
          <label className="mode-pick">
            <span className="sr-only">How the review is written</span>
            <select value={mode} onChange={(e) => onModeChange(e.target.value as Mode)}>
              <option value="live">Live agents</option>
              <option value="demo">Demo (no AI model)</option>
            </select>
          </label>
          <button type="submit" className="send" aria-label="Start review" title="Start review" disabled={offline || !topic.trim()}>
            <svg viewBox="0 0 24 24" aria-hidden><path d="M12 19V5M5 12l7-7 7 7" /></svg>
          </button>
        </div>
      </form>
      <p id="topic-error" className="field-error" aria-live="polite">{error}</p>
      <p id="topic-note" className="composer-note">{MODE_NOTE[mode]}</p>

      <div className="suggestions" role="group" aria-label="Example topics">
        {EXAMPLES.map((ex) => (
          <button key={ex.topic} type="button" className="suggestion"
            onClick={() => { setTopic(ex.topic); setError(""); box.current?.focus(); }}>
            <span className="suggestion-field">
              <svg viewBox="0 0 24 24" aria-hidden><path d={ex.icon} /></svg>
              {ex.field}
            </span>
            <span className="suggestion-topic">{ex.topic}</span>
          </button>
        ))}
      </div>
      {onOpenSample && (
        <button type="button" className="sample-link" onClick={onOpenSample}>
          Or read a finished review first <span aria-hidden>→</span>
        </button>
      )}
    </section>
  );
}

// ── 2. Working ──────────────────────────────────────────────────────────

const STEPS = ["Finding papers", "Analysing the papers", "Writing the review", "Checking the review"];

function currentStep(stages: Stage[]): number {
  const s = Object.fromEntries(stages.map((x) => [x.key, x.state]));
  if (s.critique === "active" || s.critique === "done") return 4;
  if (s.write === "active") return 3;
  // Searching again after "Search for more papers" is back at step 1.
  if (s.search === "active") return 1;
  if (s.analyse === "active") return 2;
  if (s.write === "done" || s.approve === "done") return 3;
  if (s.analyse === "done") return 2;
  return 1;
}

interface WorkingProps {
  topic: string;
  stages: Stage[];
  status: string;
  papersFound: number;
  items: ActivityItem[];
  todos: Todo[];
  onStop: () => void;
}

export function WorkingScreen({ topic, stages, status, papersFound, items, todos, onStop }: WorkingProps) {
  const step = currentStep(stages);
  const revising = step === 4 && items.some((it) => it.tool === "write_review" && it.status === "running");
  const label = revising ? "Improving the review" : STEPS[step - 1];
  return (
    <section className="screen working" aria-busy="true">
      <p className="screen-topic">{topic}</p>
      <div className="card progress-card">
        <h1>
          <span className="muted">Step {step} of 4 · </span>
          {label}
        </h1>
        <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={4} aria-valuenow={step} aria-label={`Step ${step} of 4`}>
          <i style={{ width: `${((step - 0.5) / 4) * 100}%` }} />
        </div>
        <ol className="steps">
          {STEPS.map((s, i) => {
            const n = i + 1;
            const state = n < step ? "done" : n === step ? "active" : "todo";
            return (
              <li key={s} className={state}>
                <span className="step-dot" aria-hidden>{state === "done" ? "✓" : n}</span>
                {n === step ? label : s}
                {n === 1 && papersFound > 0 && <span className="muted"> · {papersFound} papers found</span>}
              </li>
            );
          })}
        </ol>
        <p className="now"><span className="spinner" /> {status}</p>
      </div>
      <p className="muted center">
        Your review will appear on this page when it's ready. This usually takes 5–7 minutes in total.
        {step <= 2 && " You'll be asked to check the papers before writing starts."}
      </p>
      <div className="center">
        <button className="btn ghost small" onClick={onStop}>Stop this review</button>
      </div>
      <details className="details-box">
        <summary>What the agents are doing</summary>
        <div className="details-body">
          <PlanList todos={todos} />
          <ActivityFeed items={items} isLoading />
        </div>
      </details>
    </section>
  );
}

// ── 3. Needs your approval ──────────────────────────────────────────────

interface ApprovalProps {
  topic: string;
  request: ActionRequest;
  papers: Paper[];
  onDecide: (d: Decision) => void;
}

export function ApprovalScreen({ topic, request, papers, onDecide }: ApprovalProps) {
  const [removed, setRemoved] = useState<Set<string>>(new Set());
  const [focus, setFocus] = useState("");
  const [askMore, setAskMore] = useState(false);
  const [missing, setMissing] = useState("");
  const [missingError, setMissingError] = useState("");

  const kept = papers.length - removed.size;
  const toggle = (ref: string) =>
    setRemoved((prev) => {
      const next = new Set(prev);
      next.has(ref) ? next.delete(ref) : next.add(ref);
      return next;
    });

  const write = () => {
    const lead = String(request.args.instructions ?? "");
    if (!removed.size && !focus.trim()) {
      onDecide({ type: "approve" });
      return;
    }
    const instructions = focus.trim() ? `${lead}\nThe reader also asked: ${focus.trim()}`.trim() : lead;
    onDecide({ type: "edit", edited_action: { name: request.name, args: { instructions, exclude_refs: [...removed].sort() } } });
  };

  const searchMore = () => {
    if (!missing.trim()) {
      setMissingError("Say what's missing first.");
      return;
    }
    const drop = removed.size ? ` Also exclude these papers with drop_papers: ${[...removed].sort().join(", ")}.` : "";
    onDecide({ type: "reject", message: `The reader wants more papers before writing: ${missing.trim()}.${drop} Research this, then call write_review again.` });
  };

  return (
    <section className="screen approval">
      <p className="screen-topic">{topic}</p>
      <h1>{papers.length} papers found. Check them before the review is written.</h1>
      <p className="muted lead-text">Untick any paper that doesn't belong, or ask for more. Once you approve, the writer and critic take it from here.</p>

      <ul className="paper-checklist">
        {papers.map((p) => {
          const off = removed.has(p.ref);
          return (
            <li key={p.ref} className={off ? "off" : ""}>
              <label>
                <input type="checkbox" checked={!off} onChange={() => toggle(p.ref)} />
                <span className="pc-text">
                  <span className="pc-title">{p.title}</span>
                  <span className="muted small">
                    {authorLine(p, 2)} · {p.year ?? "n.d."} · {p.citations.toLocaleString()} citations
                    {paperLink(p) && <> · <a href={paperLink(p)} target="_blank" rel="noreferrer">open ↗</a></>}
                  </span>
                </span>
              </label>
            </li>
          );
        })}
      </ul>

      <label className="field" htmlFor="focus">
        <span>Anything the review should focus on? (optional)</span>
        <input id="focus" type="text" value={focus} placeholder="e.g. Emphasise real-world deployments"
          onChange={(e) => setFocus(e.target.value)} />
      </label>

      {askMore && (
        <label className="field" htmlFor="missing">
          <span>What's missing?</span>
          <input id="missing" type="text" value={missing} autoFocus aria-describedby="missing-error"
            placeholder="e.g. Papers on transformer-based models"
            onChange={(e) => { setMissing(e.target.value); setMissingError(""); }} />
          <span id="missing-error" className="field-error" aria-live="polite">{missingError}</span>
        </label>
      )}

      <div className="approval-actions">
        {askMore ? (
          <>
            <button className="btn primary" onClick={searchMore}>Search for these</button>
            <button className="btn ghost" onClick={() => setAskMore(false)}>Back</button>
          </>
        ) : (
          <>
            <button className="btn primary" onClick={write} disabled={kept === 0}>
              Write the review{removed.size ? ` from ${kept} papers` : ""}
            </button>
            <button className="btn" onClick={() => setAskMore(true)}>Search for more papers</button>
            <button className="btn link-btn" onClick={() => onDecide({ type: "reject", message: "Stop here; do not write the review." })}>
              Cancel this review
            </button>
          </>
        )}
      </div>
    </section>
  );
}

// ── 4. Your literature review ───────────────────────────────────────────

interface ReviewProps {
  state: ResearchState;
  items: ActivityItem[];
  note?: string;
  noteTone?: "warn" | "info";
}

export function ReviewScreen({ state, items, note, noteTone = "warn" }: ReviewProps) {
  const c = state.critique;
  const cc = c?.citation_check;
  const cited = cc ? cc.cited.length : citedRefs(state.draft ?? "").length;
  const invented = cc ? cc.unknown_refs.length + cc.excluded_refs_cited.length : 0;
  const found = activePapers(state).length;
  const words = (state.draft ?? "").split(/\s+/).filter(Boolean).length;
  const v = state.verification;
  const backed = v && v.sentences.length ? `${v.counts.supported + v.counts.revised} of ${v.sentences.length} claims backed by sources` : null;

  const facts = [
    `${cited} papers cited`,
    backed,
    c ? (invented ? `${invented} citations not in the paper list` : cited ? "all citations checked" : "no citations found") : null,
    c ? `critic's score ${c.mean_score.toFixed(1)}/5` : null,
    `${words.toLocaleString()} words`,
  ].filter(Boolean);

  return (
    <section className="screen review">
      <div className="review-head">
        <div>
          <h1>Your literature review</h1>
          <p className={`facts ${invented ? "bad" : ""}`}>{facts.join(" · ")}</p>
        </div>
        <button className="btn primary" onClick={() => downloadReview(state)}>Download</button>
      </div>
      {note && <p className={`banner ${noteTone}`}>{note}</p>}

      <SourceCheck verification={state.verification} />

      <article className="card paper-sheet">
        <ReviewBody state={state} />
      </article>

      <details className="details-box">
        <summary>How this review was made</summary>
        <div className="details-body made">
          <p>
            The search agents found <b>{found}</b> relevant papers; the writer cited <b>{cited}</b>.
            {c && <> The critic rated it <b>{c.mean_score.toFixed(1)}/5</b> ({VERDICT[c.verdict].toLowerCase()}).</>}
          </p>
          {c && (
            <div>
              <h3>Critic's scores and notes</h3>
              <Scores critique={c} />
            </div>
          )}
          <div>
            <h3>All papers found</h3>
            <AllPapers state={state} />
          </div>
          <div>
            <h3>What the agents did</h3>
            <ActivityFeed items={items} isLoading={false} />
          </div>
        </div>
      </details>
    </section>
  );
}

// ── Stopped / loading ───────────────────────────────────────────────────

export function StoppedScreen({ topic, reason, onRetry, onNew }: { topic: string; reason: string; onRetry: () => void; onNew: () => void }) {
  return (
    <section className="screen stopped">
      <p className="screen-topic">{topic}</p>
      <div className="card progress-card">
        <h1>This review didn't finish</h1>
        <p className="muted">{reason}</p>
        <div className="approval-actions">
          <button className="btn primary" onClick={onRetry}>Try again</button>
          <button className="btn" onClick={onNew}>Start a different review</button>
        </div>
      </div>
    </section>
  );
}

export function LoadingScreen() {
  return (
    <section className="screen working">
      <p className="now center"><span className="spinner" /> Opening the review…</p>
    </section>
  );
}
