import type { Todo } from "../types";
import { AGENTS, SOURCE_LABEL, type ActivityItem } from "../lib/activity";

export function PlanList({ todos }: { todos: Todo[] }) {
  if (!todos.length) return null;
  const done = todos.filter((t) => t.status === "completed").length;
  return (
    <div className="card plan">
      <div className="card-head">
        <h3>Plan</h3>
        <span className="muted small">
          {done}/{todos.length} done
        </span>
      </div>
      <div className="progress"><i style={{ width: `${(done / todos.length) * 100}%` }} /></div>
      <ol>
        {todos.map((t, i) => (
          <li key={i} className={t.status}>
            <span className="todo-mark" aria-hidden>
              {t.status === "completed" ? "✓" : t.status === "in_progress" ? "" : ""}
            </span>
            {t.content}
          </li>
        ))}
      </ol>
    </div>
  );
}

const STATUS_TEXT: Record<ActivityItem["status"], string> = {
  running: "Running",
  done: "Done",
  error: "Rejected",
  awaiting: "Waiting for you",
  stopped: "Stopped",
};

export function ActivityFeed({ items, isLoading }: { items: ActivityItem[]; isLoading: boolean }) {
  if (!items.length) {
    return (
      <div className="card empty-feed">
        <span className="pulse" /> {isLoading ? "The research lead is planning…" : "No activity yet."}
      </div>
    );
  }
  return (
    <ol className="feed">
      {items.map((it) => (
        <li key={it.id} className={`step agent-${it.agent} ${it.status}`}>
          <div className="step-rail">
            <span className="avatar">{AGENTS[it.agent].label[0]}</span>
          </div>
          <div className="step-body">
            <div className="step-head">
              <span className="agent-name">{AGENTS[it.agent].label}</span>
              <span className={`status ${it.status}`}>
                {it.status === "running" && <span className="spinner" />}
                {STATUS_TEXT[it.status]}
              </span>
            </div>
            {it.kind === "tool" ? (
              <p className="step-title">
                {it.title}
                {it.detail && <span className="step-detail">: {it.detail}</span>}
              </p>
            ) : (
              <p className="step-message">{it.result}</p>
            )}
            {it.sources && (
              <div className="sources">
                {it.sources.map((s) => (
                  <span key={s.source} className={`source-pill ${s.count ? "" : "zero"}`}>
                    {SOURCE_LABEL[s.source] ?? s.source} <b>{s.count}</b>
                  </span>
                ))}
              </div>
            )}
            {it.kind === "tool" && it.result && <p className="step-result">{it.result}</p>}
          </div>
        </li>
      ))}
    </ol>
  );
}
