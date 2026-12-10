"use client";

/**
 * The run trail of a QueryMesh research run, shared by the Research page and the Unified ask
 * page: a thread with a node per step, a tally beside searches and grades, and a clock.
 */

import { type ResearchStatus, lastGrade, timelineLines } from "../../lib/research-stream";
import { useElapsed } from "./use-elapsed";

/** What a run trail needs: the steps so far, when the run started, and how long it took. */
export interface RunProgress {
  statuses: ResearchStatus[];
  startedAt: number;
  elapsedMs: number | null;
}

/** Seconds with one decimal, for a finished run. */
export function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

// A tally never draws more squares than this, so a long run stays on one line.
const TALLY_MAX = 40;

/** One square per passage found; the ones the grader kept are filled with the marker yellow. */
function Tally({ found, kept }: { found: number; kept: number | null }) {
  const label = kept === null ? `${found} passages found` : `kept ${kept} of ${found}`;
  return (
    <span className="tally" role="img" aria-label={label}>
      {Array.from({ length: Math.min(found, TALLY_MAX) }, (_, index) => (
        <span key={index} className={kept !== null && index < kept ? "kept" : undefined} />
      ))}
    </span>
  );
}

/** The trail of one run: a thread with a node per step, and a tally beside searches and grades. */
function RunTrail({ run, running }: { run: RunProgress; running: boolean }) {
  const lines = timelineLines(run.statuses, running);
  return (
    <ol className="trail" aria-label="Research run">
      {lines.map((line) => (
        <li
          key={line.key}
          className={`trail-step ${line.state}`}
          aria-current={line.state === "working" ? "step" : undefined}
        >
          <span className="trail-node" aria-hidden="true" />
          <span className="trail-label">{line.label}</span>
          {line.found !== null ? <Tally found={line.found} kept={line.kept} /> : null}
        </li>
      ))}
    </ol>
  );
}

/** A running run shows its trail and a clock; a finished one folds into one line you can open. */
export function RunView({ run, running }: { run: RunProgress; running: boolean }) {
  const waited = useElapsed(running ? run.startedAt : null);
  if (running) {
    return (
      <div className="run" role="status" aria-live="polite">
        <p className="run-head">
          <span>Researching</span>
          <span className="run-clock">{seconds(waited)}</span>
        </p>
        <RunTrail run={run} running />
      </div>
    );
  }
  const grade = lastGrade(run.statuses);
  return (
    <details className="run">
      <summary className="run-head">
        <span>Research run</span>
        {grade ? <Tally found={grade.found} kept={grade.kept} /> : null}
        <span className="run-clock">{run.elapsedMs === null ? "" : seconds(run.elapsedMs)}</span>
      </summary>
      <RunTrail run={run} running={false} />
    </details>
  );
}
