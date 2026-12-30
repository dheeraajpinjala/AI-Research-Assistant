import type { ResearchState } from "../types";
import gnnTraffic from "../samples/gnn-traffic.json";

/** Finished reviews shipped with the UI, so visitors can read real output at once,
 *  even when the agent server is asleep. Each is an unedited Live review. */
export interface SampleReview {
  id: string;
  topic: string;
  made: string; // ISO date
  models: string;
  state: ResearchState;
}

export const SAMPLES: SampleReview[] = [gnnTraffic as unknown as SampleReview];

export function sampleNote(s: SampleReview): string {
  const date = new Date(`${s.made}T12:00:00Z`).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" });
  return `Sample review, made by the Live agents on ${date} and shown unedited. Models: ${s.models}.`;
}
