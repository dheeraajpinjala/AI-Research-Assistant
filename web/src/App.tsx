import { useEffect, useMemo, useRef, useState } from "react";
import { useStream } from "@langchain/langgraph-sdk/react";
import type { AgentEvent, Decision, HITLRequest, Mode, ResearchState, SavedThread } from "./types";
import {
  API_URL, ASSISTANT, IS_HOSTED, activePapers, cleanState, hasReviewCopy, loadReviewCopy, loadThreads, removeThread,
  saveReviewCopy, saveThread,
} from "./lib/research";
import { buildActivity } from "./lib/activity";
import { SAMPLES, sampleNote } from "./lib/samples";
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
  const [mode, setMode] = useState<Mode>(
    // A hosted demo runs on a small free model quota, so it opens in Demo; Live is one click away.
    () => (localStorage.getItem("research-assistant.mode") as Mode) || (IS_HOSTED ? "demo" : "live"),
  );
  const [sampleId, setSampleId] = useState<string | null>(null);
  const sample = SAMPLES.find((x) => x.id === sampleId) ?? null;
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
  // The browser's copy of a finished review, for when the agent server no longer has it.
  const copy = useMemo(
    () => (threadId && !busy && !state.draft ? loadReviewCopy(threadId) : null),
    [threadId, busy, state.draft],
  );
  const showCopy = Boolean(copy && errorText && !request);

  // Exactly one screen at a time.
  const view: View = !threadId && !busy ? "start"
    : request && !busy ? "approval"
    : busy ? "working"
    : showCopy ? "review"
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
  const shownStatuses: Record<string, ReviewStatus> = Object.fromEntries(
    Object.entries(statuses).map(([id, s]) => [id, s === "missing" && hasReviewCopy(id) ? "ready" : s]),
  );
  if (liveStatus && threadId) shownStatuses[threadId] = liveStatus;

  useEffect(() => {
    if (threadId && view === "review" && state.draft && !busy) saveReviewCopy(threadId, state);
  }, [threadId, view, state, busy]);

  const start = (newTopic: string) => {
    setSampleId(null);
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
    setSampleId(null);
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
    setSampleId(null);
    setThreadId(null);
    stream.switchThread(null);
    setEvents([]);
  };

  const [navOpen, setNavOpen] = useState(false);
  const closeNav = () => setNavOpen(false);

  return (
    <div className={`app ${navOpen ? "nav-open" : ""}`}>
      <aside className="sidebar" aria-label="Reviews">
        <div className="side-top">
          <div className="brand">
            <span className="logo" aria-hidden>
              <svg viewBox="0 0 32 32"><path d="M9 22l5-12 4 8 2-4 3 8" /></svg>
            </span>
            <strong>Research Assistant</strong>
          </div>
          <button className="icon-btn nav-close" onClick={closeNav} aria-label="Close menu">
            <svg viewBox="0 0 24 24" aria-hidden><path d="M6 6l12 12M18 6L6 18" /></svg>
          </button>
        </div>
        <button className="new-review" onClick={() => { newReview(); closeNav(); }} disabled={busy || (view === "start" && !sample)}>
          <svg viewBox="0 0 24 24" aria-hidden><path d="M12 5v14M5 12h14" /></svg>
          New review
        </button>
        <nav className="reviews samples" aria-label="Sample reviews">
          <h2>Sample review</h2>
          <ul>
            {SAMPLES.map((x) => (
              <li key={x.id} className={x.id === sampleId ? "active" : ""}>
                <button className="review-item" disabled={busy} aria-current={x.id === sampleId ? "page" : undefined}
                  onClick={() => { setSampleId(x.id); closeNav(); }}>
                  <span className="review-topic">{x.topic}</span>
                  <span className="review-meta"><span className="status-pill sample">Sample</span></span>
                </button>
              </li>
            ))}
          </ul>
        </nav>
        <ReviewsList threads={threads} statuses={shownStatuses} activeId={threadId} busy={busy}
          onOpen={(t) => { openThread(t); closeNav(); }}
          onForget={(id) => { setThreads(removeThread(id)); if (id === threadId) newReview(); }} />
        <p className="side-foot">Semantic Scholar · arXiv · OpenAlex · Crossref · PubMed · CORE</p>
      </aside>
      <button className="nav-backdrop" aria-label="Close menu" tabIndex={-1} onClick={closeNav} />

      <div className="main-col">
        <header className="main-head">
          <button className="icon-btn nav-open-btn" onClick={() => setNavOpen(true)} aria-label="Open reviews">
            <svg viewBox="0 0 24 24" aria-hidden><path d="M4 7h16M4 12h16M4 17h16" /></svg>
          </button>
          <span className="head-title">{sample ? sample.topic : view === "start" ? <span className="head-brand">Research Assistant</span> : topic}</span>
          {backend === "down" && <span className="conn down">Agent server offline</span>}
          {sample ? <span className="head-tag">Sample</span> : view !== "start" && mode === "demo" && <span className="head-tag">Demo</span>}
        </header>

        <main className="main">
          {backend === "down" && (
            <div className="banner bad">
              {IS_HOSTED
                ? <>The agent server isn't answering. Try again in a minute; saved reviews still open from this browser.</>
                : <>Can't reach the agent server at <code>{API_URL}</code>. Start it with <code>langgraph dev</code> in the project folder.</>}
            </div>
          )}

          {sample && <ReviewScreen key={sample.id} state={sample.state} items={[]} note={sampleNote(sample)} noteTone="info" />}
          {!sample && view === "start" && (
            <StartScreen mode={mode} offline={backend === "down"} onModeChange={setMode} onStart={start}
              onOpenSample={SAMPLES.length ? () => setSampleId(SAMPLES[0].id) : undefined} />
          )}
          {!sample && view === "loading" && <LoadingScreen />}
          {!sample && view === "working" && (
            <WorkingScreen topic={topic} stages={stages} status={status} papersFound={activePapers(state).length}
              items={activity} todos={state.todos ?? []} onStop={stopReview} />
          )}
          {!sample && view === "approval" && request && (
            <ApprovalScreen key={stream.interrupt?.id ?? "hitl"} topic={topic} request={request} papers={activePapers(state)} onDecide={decide} />
          )}
          {!sample && view === "review" && (
            <ReviewScreen state={showCopy && copy ? copy : state} items={showCopy ? [] : activity} noteTone={showCopy ? "info" : "warn"}
              note={showCopy ? "This is the copy saved in your browser. The agent server has restarted since, so the activity log is gone."
                : errorText ? `The last step didn't finish, so this may be an earlier draft. ${errorText}` : undefined} />
          )}
          {!sample && view === "stopped" && (
            <StoppedScreen topic={topic}
              reason={errorText ?? state.notice ?? "The review was stopped before it was written."}
              onRetry={() => start(topic)} onNew={newReview} />
          )}
        </main>
      </div>
    </div>
  );
}

function describeError(err: unknown, mode: Mode): string {
  const text = err instanceof Error ? err.message : String(err);
  if (/api[_ ]?key|auth|401|credential/i.test(text)) {
    return IS_HOSTED
      ? "The agents couldn't sign in to the model provider. Start a new review in Demo mode to try the app without a model."
      : "The agents couldn't sign in to the model provider. Add your API key to the project's .env file, restart `langgraph dev`, or start a new review in Demo mode.";
  }
  if (/rate.?limit|429|too large|tokens per minute/i.test(text)) {
    return "The model provider's usage limit was reached. Wait a minute and try again.";
  }
  if (mode === "live" && /internal error/i.test(text)) {
    // The agent server hides the real error from the browser.
    return IS_HOSTED
      ? "Something went wrong on the agent server. This is usually the free model quota running out: try again later, or start a new review in Demo mode."
      : "Something went wrong on the agent server. On a free plan this is usually the usage limit: wait a minute and try again. The `langgraph dev` terminal shows the exact cause.";
  }
  return `Something went wrong: ${text}`;
}
