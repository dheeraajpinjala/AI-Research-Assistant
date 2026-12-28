import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Critique, Paper, ResearchState } from "../types";
import { allPapers, authorLine, citedRefs, paperLink, reviewMarkdown } from "../lib/research";
import { PapersTable } from "./PapersTable";

const CRITERIA: [keyof Critique, string][] = [
  ["coverage", "Coverage"],
  ["grounding", "Grounding"],
  ["synthesis", "Synthesis"],
  ["critical_depth", "Critical depth"],
  ["structure", "Structure"],
];

export const VERDICT: Record<Critique["verdict"], string> = {
  accept: "Accepted",
  revise: "Needs revision",
  research_more: "Needs more research",
};

export function downloadReview(state: ResearchState) {
  const blob = new Blob([reviewMarkdown(state)], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${(state.topic || "review").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 60)}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
}

export function Scores({ critique }: { critique: Critique }) {
  return (
    <div className="scores-grid">
      <div className="scores">
        {CRITERIA.map(([key, label]) => {
          const v = Number(critique[key]);
          return (
            <div key={key} className="score-row">
              <span>{label}</span>
              <span className="score-bar" role="img" aria-label={`${label} ${v} of 5`}>
                {[1, 2, 3, 4, 5].map((i) => <i key={i} className={i <= v ? "on" : ""} />)}
              </span>
              <b>{v}</b>
            </div>
          );
        })}
      </div>
      {critique.issues.length > 0 && (
        <ul className="critic-notes">
          {critique.issues.map((i, n) => <li key={n}>{i}</li>)}
        </ul>
      )}
    </div>
  );
}

export function ReviewBody({ state }: { state: ResearchState }) {
  const draft = state.draft ?? "";
  const byRef = new Map<string, Paper>(allPapers(state).map((p) => [p.ref, p]));
  const refs = citedRefs(draft);
  // Turn [P3] into links so they can be styled and point at the reference list.
  const linked = draft.replace(/\[(P\d+)\]/g, (_, r) => `[${r}](#ref-${r})`);

  return (
    <>
      <div className="prose">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            a: ({ href, children }) => {
              if (href?.startsWith("#ref-")) {
                const ref = href.slice(5);
                const p = byRef.get(ref);
                return (
                  <a className={`cite ${p ? "" : "unknown"}`} href={href} title={p ? `${p.title} (${p.year ?? "n.d."})` : "Not in the paper list"}>
                    {ref}
                  </a>
                );
              }
              return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
            },
          }}
        >
          {linked}
        </ReactMarkdown>
      </div>
      <section className="references">
        <h2>References</h2>
        {refs.length === 0 && <p className="muted small">This draft doesn't cite any papers from the list.</p>}
        <ol>
          {refs.map((r) => {
            const p = byRef.get(r);
            return (
              <li key={r} id={`ref-${r}`}>
                <span className="ref">{r}</span>
                {p ? (
                  <span>
                    {authorLine(p, 6)} ({p.year ?? "n.d."}). <i>{p.title}</i>. {p.venue ?? p.source}.{" "}
                    {paperLink(p) && <a href={paperLink(p)} target="_blank" rel="noreferrer">Link ↗</a>}
                  </span>
                ) : (
                  <span className="bad">Not in the paper list</span>
                )}
              </li>
            );
          })}
        </ol>
      </section>
    </>
  );
}

export function AllPapers({ state }: { state: ResearchState }) {
  const papers = allPapers(state);
  if (!papers.length) return null;
  const cited = new Set(citedRefs(state.draft ?? ""));
  return <PapersTable papers={papers} cited={cited} />;
}
