/** What the chat shows while an answer is prepared, before its first words arrive. */

/** One waiting stage: shown from `afterMs` after the question was sent. */
interface WaitingStage {
  afterMs: number;
  text: string;
}

// Before the server's first status note, the API is checking, routing, and searching. These
// labels describe that work in turn, so the screen is never idle (owner, 2026-12-08).
export const WAITING_STAGES: WaitingStage[] = [
  { afterMs: 0, text: "Reading your question" },
  { afterMs: 1500, text: "Searching your documents and tables" },
  { afterMs: 9000, text: "Still working on it" },
];

/** The label for a wait of `elapsedMs`: the last stage whose start time has passed. */
export function waitingLabel(elapsedMs: number): string {
  let label = WAITING_STAGES[0].text;
  for (const stage of WAITING_STAGES) {
    if (elapsedMs >= stage.afterMs) {
      label = stage.text;
    }
  }
  return label;
}

/** The server's latest status note wins; until one arrives, the timed waiting label shows. */
export function progressLabel(serverNote: string | null, elapsedMs: number): string {
  return serverNote ?? waitingLabel(elapsedMs);
}
