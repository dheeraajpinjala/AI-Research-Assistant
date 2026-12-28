import type { SavedThread } from "../types";
import { STATUS_LABEL, type ReviewStatus } from "../lib/threadStatus";

interface Props {
  threads: SavedThread[];
  statuses: Record<string, ReviewStatus>;
  activeId: string | null;
  busy: boolean;
  onOpen: (t: SavedThread) => void;
  onForget: (id: string) => void;
}

/** Left column: every review you've started, with a plain status. */
export function ReviewsList({ threads, statuses, activeId, busy, onOpen, onForget }: Props) {
  return (
    <aside className="reviews" aria-label="Your reviews">
      <h2>Your reviews</h2>
      {threads.length === 0 ? (
        <p className="muted small">Reviews you start will be listed here.</p>
      ) : (
        <ul>
          {threads.map((t) => {
            const status = statuses[t.id] ?? "unknown";
            return (
              <li key={t.id} className={t.id === activeId ? "active" : ""}>
                <button className="review-item" onClick={() => onOpen(t)} disabled={busy && t.id !== activeId}
                  aria-current={t.id === activeId ? "page" : undefined}>
                  <span className="review-topic">{t.topic}</span>
                  <span className="review-meta">
                    {STATUS_LABEL[status] && <span className={`status-pill ${status}`}>{STATUS_LABEL[status]}</span>}
                    {t.mode === "demo" && <span className="demo-tag">Demo</span>}
                  </span>
                </button>
                <button className="forget" aria-label={`Remove "${t.topic}" from this list`} title="Remove from this list"
                  onClick={() => onForget(t.id)} disabled={busy && t.id === activeId}>
                  ×
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </aside>
  );
}
