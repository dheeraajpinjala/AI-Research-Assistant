import type { CheckedSentence, SentenceStatus, Verification } from "../types";
import { STATUS_TEXT, sourceCheckSummary } from "../lib/research";

const ORDER: SentenceStatus[] = ["supported", "revised", "partly", "not_supported", "unchecked"];
const NEEDS_CHECK = new Set<SentenceStatus>(["partly", "not_supported", "unchecked"]);

/** How much of the review its cited papers back up, sentence by sentence. */
export function SourceCheck({ verification }: { verification?: Verification | null }) {
  const summary = sourceCheckSummary(verification);
  if (!verification || !summary) {
    return (
      <section className="card source-check" aria-labelledby="source-check-title">
        <h2 id="source-check-title">Source check</h2>
        <p className="mute">
          The sentences in this review weren't checked against their papers. Treat specific claims and numbers as
          unverified, and check them in the cited papers.
        </p>
      </section>
    );
  }

  const { sentences, counts } = verification;
  const total = sentences.length;
  const toCheck = sentences.filter((s) => NEEDS_CHECK.has(s.status));

  return (
    <section className="card source-check" aria-labelledby="source-check-title">
      <h2 id="source-check-title">Source check</h2>
      <p>{summary}</p>

      <div className="check-bar" role="img" aria-label={ORDER.map((s) => `${counts[s]} ${STATUS_TEXT[s].toLowerCase()}`).join(", ")}>
        {ORDER.filter((s) => counts[s]).map((s) => (
          <i key={s} className={`seg ${s}`} style={{ flexGrow: counts[s] }} title={`${STATUS_TEXT[s]}: ${counts[s]}`} />
        ))}
      </div>
      <ul className="check-legend">
        {ORDER.filter((s) => counts[s]).map((s) => (
          <li key={s}><i className={`dot ${s}`} />{STATUS_TEXT[s]} <b>{counts[s]}</b></li>
        ))}
      </ul>

      {toCheck.length > 0 && (
        <div className="check-list">
          <h3>Check these before relying on them</h3>
          <ul>{toCheck.map((s, i) => <SentenceRow key={i} s={s} />)}</ul>
        </div>
      )}

      <details className="check-all">
        <summary>All {total} cited sentences</summary>
        <ul>{sentences.map((s, i) => <SentenceRow key={i} s={s} />)}</ul>
      </details>

      <p className="fine">
        {verification.demo
          ? "Demo mode runs no AI model: only code checks were made (exact quotes from an abstract, and numbers)."
          : "Checked by an AI model against each cited paper's title, authors and abstract, not the full paper. A claim from a paper's full text can show as not backed."}
      </p>
    </section>
  );
}

function SentenceRow({ s }: { s: CheckedSentence }) {
  return (
    <li className="check-row">
      <span className={`check-pill ${s.status}`}>{STATUS_TEXT[s.status]}</span>
      <p className="check-text">{s.text.replace(/\*\*/g, "")}</p>
      {s.status === "revised" && s.original && (
        <p className="check-why">Originally: <s>{s.original.replace(/\*\*/g, "")}</s></p>
      )}
      {s.reason && s.status !== "supported" && <p className="check-why">{s.reason}</p>}
    </li>
  );
}
