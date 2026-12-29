import { useEffect, useMemo, useRef, useState } from "react";
import { useStream } from "@langchain/langgraph-sdk/react";
import type { AgentEvent, Decision, HITLRequest, Mode, ResearchState, SavedThread } from "./types";
import { API_URL, ASSISTANT, activePapers, cleanState, loadThreads, removeThread, saveThread } from "./lib/research";
import { buildActivity } from "./lib/activity";
import { buildStages, statusLine } from "./lib/stages";
import { useReviewStatuses, type ReviewStatus } from "./lib/threadStatus";
import { ReviewsList } from "./components/ReviewsList";
import { ApprovalScreen, LoadingScreen, ReviewScreen, StartScreen, StoppedScreen, WorkingScreen } from "./components/Screens";

const STREAM_OPTS = {
  streamMode: ["values", "updates", "custom"] as ("values" | "updates" | "custom")[],
  streamSubgraphs: true, // database results are reported from inside the search subagent
  config: { recursion_limit: 200 },
};

type View = "start" | "loading" | "working" | "approval" | "review" | "stopped";

export default function App() {
  const [mode, setMode] = useState<Mode>(() => (localStorage.getItem("research-assistant.mode") as Mode) || "live");
  const [threadId, setThreadId] = useState<string | null>(null);
  const [threads, setThreads] = useState<SavedThread[]>(loadThreads);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [backend, setBackend] = useState<"checking" | "up" | "down">("checking");
  const pendingTopic = useRef<string | null>(null);
  const [stopTick, setStopTick] = useState(0);

  useEffect(() => {
    fetch(`${API_URL}/ok`)
      .then((r) => setBackend(r.ok ? "up" : "down"))
      .catch(() => setBackend("down"));
  }, []);

  useEffect(() => localStorage.setItem("research-assistant.mode", mode), [mode]);

  const stream = useStream<ResearchState>({
    apiUrl: API_URL,
    assistantId: ASSISTANT[mode],
    threadId,
    fetchStateHistory: false,
    reconnectOnMount: true,
    onThreadId: (id) => {
      setThreadId(id);
      if (pendingTopic.current) {
        setThreads(saveThread({ id, topic: pendingTopic.current, mode, createdAt: Date.now() }));
        pendingTopic.current = null;
      }
    },
    onCustomEvent: (data) => setEvents((prev) => [...prev, { ...(data as Omit<AgentEvent, "at">), at: Date.now() }]),
  });

  // Reviews saved before the backend cleaned abstracts can still hold markup such as <jats:p>.
  const state = useMemo(() => cleanState((stream.values ?? {}) as ResearchState), [stream.values]);
  const hitl = stream.interrupt?.value as HITLRequest | undefined;
  const request = hitl?.action_requests?.[0];
  const busy = stream.isLoading;
  const activity = useMemo(
    () => buildActivity(state.messages ?? [], events, { isLoading: busy, awaitingApproval: Boolean(request) }),
    [state.messages, events, busy, request],
  );
  const errorText = stream.error ? describeError(stream.error, mode) : null;
  const saved = threads.find((t) => t.id === threadId);
  const topic = state.topic || saved?.topic || pendingTopic.current || "";

  // Exactly one screen at a time.
  const view: View = !threadId && !busy ? "start"
    : request && !busy ? "approval"
    : busy ? "working"
    : errorText ? (state.draft ? "review" : "stopped")
    : !state.topic ? "loading"
    : state.draft ? "review"
    : "stopped";

  const runStatus = { busy, awaiting: Boolean(request), hasTodos: Boolean(state.todos?.length), failed: Boolean(errorText) };
  const stages = buildStages(activity, runStatus);
  const status = statusLine(activity, { ...runStatus, finished: view === "review" });

  // Statuses for "Your reviews". The open review uses what's on screen, which is newer.
  const statuses = useReviewStatuses(threads, `${threadId}:${view}:${stopTick}`);
  const liveStatus: ReviewStatus | undefined = !threadId ? undefined
    : view === "working" ? "working" : view === "approval" ? "approval" : view === "review" ? "ready" : view === "stopped" ? "stopped" : undefined;
  const shownStatuses = liveStatus && threadId ? { ...statuses, [threadId]: liveStatus } : statuses;

  const start = (newTopic: string) => {
    setEvents([]);
    pendingTopic.current = newTopic;
    setThreadId(null);
    stream.switchThread(null);
    stream.submit(
      { messages: [{ type: "human", content: `Write a literature review on: ${newTopic}` }], topic: newTopic, papers: {} } as never,
      STREAM_OPTS,
    );
  };

  const decide = (decision: Decision) => {
    stream.submit(undefined, { ...STREAM_OPTS, command: { resume: { decisions: [decision] } } });
  };

  const openThread = (t: SavedThread) => {
    if (t.id === threadId) return;
    setEvents([]);
    setMode(t.mode);
    setThreadId(t.id);
  };

  // stop() also cancels the run on the agent server.
  const stopReview = async () => {
    await stream.stop();
    setStopTick((n) => n + 1);
  };

  const newReview = () => {
    setThreadId(null);
    stream.switchThread(null);
    setEvents([]);
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden>
            <svg viewBox="0 0 32 32"><path d="M9 22l5-12 4 8 2-4 3 8" /></svg>
          </span>
          <strong>Research Assistant</strong>
        </div>
        <div className="topbar-right">
          {backend === "down" && <span className="conn down">Agent server offline</span>}
          <button className="btn primary small" onClick={newReview} disabled={busy || view === "start"}>
            New review
          </button>
          <Settings mode={mode} disabled={busy} onChange={(m) => { setMode(m); newReview(); }} />
        </div>
      </header>

      <div className="layout">
        <ReviewsList threads={threads} statuses={shownStatuses} activeId={threadId} busy={busy}
          onOpen={openThread} onForget={(id) => { setThreads(removeThread(id)); if (id === threadId) newReview(); }} />

        <main className="main">
          {backend === "down" && (
            <div className="banner bad">
              Can't reach the agent server at <code>{API_URL}</code>. Start it with <code>langgraph dev</code> in the project folder.
            </div>
          )}

          {view === "start" && <StartScreen mode={mode} offline={backend === "down"} onStart={start} />}
          {view === "loading" && <LoadingScreen />}
          {view === "working" && (
            <WorkingScreen topic={topic} stages={stages} status={status} papersFound={activePapers(state).length}
              items={activity} todos={state.todos ?? []} onStop={stopReview} />
          )}
          {view === "approval" && request && (
            <ApprovalScreen key={stream.interrupt?.id ?? "hitl"} topic={topic} request={request} papers={activePapers(state)} onDecide={decide} />
          )}
          {view === "review" && (
            <ReviewScreen state={state} items={activity}
              note={errorText ? `The last step didn't finish, so this may be an earlier draft. ${errorText}` : undefined} />
          )}
          {view === "stopped" && (
            <StoppedScreen topic={topic}
              reason={errorText ?? "The review was stopped before it was written."}
              onRetry={() => start(topic)} onNew={newReview} />
          )}
        </main>
      </div>
    </div>
  );
}

function Settings({ mode, disabled, onChange }: { mode: Mode; disabled: boolean; onChange: (m: Mode) => void }) {
  return (
    <details className="settings">
      <summary aria-label="Settings">Settings</summary>
      <div className="settings-panel" role="radiogroup" aria-label="How reviews are written">
        <p className="settings-title">How reviews are written</p>
        {([
          ["live", "Live", "AI agents search, read and write. Uses your API key."],
          ["demo", "Demo", "Real searches, template text. No model is called, so it's free."],
        ] as [Mode, string, string][]).map(([m, name, what]) => (
          <label key={m} className={`settings-option ${mode === m ? "on" : ""}`}>
            <input type="radio" name="mode" checked={mode === m} disabled={disabled}
              onChange={() => m !== mode && onChange(m)} />
            <span><b>{name}</b><span className="muted small">{what}</span></span>
          </label>
        ))}
      </div>
    </details>
  );
}

function describeError(err: unknown, mode: Mode): string {
  const text = err instanceof Error ? err.message : String(err);
  if (/api[_ ]?key|auth|401|credential/i.test(text)) {
    return "The agents couldn't sign in to the model provider. Add your API key to the project's .env file, restart `langgraph dev`, or switch to Demo in Settings.";
  }
  if (/rate.?limit|429|too large|tokens per minute/i.test(text)) {
    return "The model provider's usage limit was reached. Wait a minute and try again.";
  }
  if (mode === "live" && /internal error/i.test(text)) {
    // The agent server hides the real error from the browser.
    return "Something went wrong on the agent server. On a free plan this is usually the usage limit: wait a minute and try again. The `langgraph dev` terminal shows the exact cause.";
  }
  return `Something went wrong: ${text}`;
}
