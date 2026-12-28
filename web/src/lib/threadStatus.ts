import { useEffect, useState } from "react";
import type { SavedThread } from "../types";
import { API_URL } from "./research";

/** What the "Your reviews" list says about each review. */
export type ReviewStatus = "working" | "approval" | "ready" | "stopped" | "missing" | "unknown";

export const STATUS_LABEL: Record<ReviewStatus, string> = {
  working: "Working…",
  approval: "Needs your approval",
  ready: "Ready",
  stopped: "Stopped",
  missing: "Not found",
  unknown: "",
};

async function fetchStatus(id: string): Promise<ReviewStatus> {
  try {
    const r = await fetch(`${API_URL}/threads/${id}`);
    if (r.status === 404) return "missing";
    if (!r.ok) return "unknown";
    const t = await r.json();
    if (t.status === "busy") return "working";
    // A stopped run also leaves the thread "interrupted", but with no request pending.
    const pending = Object.values(t.interrupts ?? {}).some((list) => Array.isArray(list) && list.length > 0);
    if (t.status === "interrupted" && pending) return "approval";
    if (t.status === "error") return "stopped";
    return t.values?.draft ? "ready" : "stopped";
  } catch {
    return "unknown";
  }
}

/** Status of every saved review, from the agent server. Refreshes when `refreshKey`
 *  changes and every 15 seconds while any review is still working. */
export function useReviewStatuses(threads: SavedThread[], refreshKey: string): Record<string, ReviewStatus> {
  const [statuses, setStatuses] = useState<Record<string, ReviewStatus>>({});
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    Promise.all(threads.map(async (t) => [t.id, await fetchStatus(t.id)] as const)).then((entries) => {
      if (!cancelled) setStatuses(Object.fromEntries(entries));
    });
    return () => {
      cancelled = true;
    };
  }, [threads, refreshKey, tick]);

  const anyWorking = Object.values(statuses).includes("working");
  useEffect(() => {
    if (!anyWorking) return;
    const id = setInterval(() => setTick((n) => n + 1), 15_000);
    return () => clearInterval(id);
  }, [anyWorking]);

  return statuses;
}

