/** Splits an answer into text and citation markers like [1], so each marker can be a button. */

export type AnswerSegment = { kind: "text"; text: string } | { kind: "cite"; id: number };

/** Turn one bracket group such as "1" or "1, 2" into citation segments joined by ", ". */
function citeSegments(group: string): AnswerSegment[] {
  const ids = group.split(",").map((part) => Number(part.trim()));
  return ids.flatMap((id, index) =>
    index === 0
      ? [{ kind: "cite" as const, id }]
      : [{ kind: "text" as const, text: ", " }, { kind: "cite" as const, id }],
  );
}

/** Split the answer at each [n] or [n, m] marker, keeping the text between markers in order. */
export function splitCitations(text: string): AnswerSegment[] {
  const segments: AnswerSegment[] = [];
  let last = 0;
  for (const match of text.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
    const index = match.index ?? 0;
    if (index > last) {
      segments.push({ kind: "text", text: text.slice(last, index) });
    }
    segments.push(...citeSegments(match[1]));
    last = index + match[0].length;
  }
  if (last < text.length) {
    segments.push({ kind: "text", text: text.slice(last) });
  }
  return segments;
}

/**
 * One line of an answer. Bullet lines start with "*" or "-" and the marker is removed.
 * Markdown heading lines ("## Title") carry their level in `heading` and lose the hashes;
 * a line that is entirely bold ("**Summary**") is treated as a level-3 heading.
 * A Markdown rule line ("---", "***", "___") sets `rule` and has no text.
 */
export interface AnswerLine {
  bullet: boolean;
  text: string;
  heading?: number;
  rule?: boolean;
}

/** Classify one trimmed line as a heading, a bullet, or plain text. */
function toAnswerLine(line: string): AnswerLine {
  if (/^([-*_])(\s*\1){2,}$/.test(line)) {
    return { bullet: false, text: "", rule: true };
  }
  const heading = /^(#{1,6})\s+(.*)$/.exec(line);
  if (heading) {
    return { bullet: false, text: heading[2], heading: heading[1].length };
  }
  const boldLine = /^\*\*([^*]+?):?\*\*:?$/.exec(line);
  if (boldLine) {
    return { bullet: false, text: boldLine[1], heading: 3 };
  }
  const bullet = /^[*-]\s+(.*)$/.exec(line);
  return bullet ? { bullet: true, text: bullet[1] } : { bullet: false, text: line };
}

/** Split an answer into lines, marking headings and the lines that start as bullet points. */
export function answerLines(text: string): AnswerLine[] {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map(toAnswerLine);
}

/** A run of answer text, bold when the model wrapped it in **double asterisks**. */
export interface EmphasisPart {
  strong: boolean;
  text: string;
}

/** Split text at **bold** spans so they can render as <strong> without raw asterisks. */
export function splitEmphasis(text: string): EmphasisPart[] {
  const parts: EmphasisPart[] = [];
  let last = 0;
  for (const match of text.matchAll(/\*\*(.+?)\*\*/g)) {
    const index = match.index ?? 0;
    if (index > last) {
      parts.push({ strong: false, text: text.slice(last, index) });
    }
    parts.push({ strong: true, text: match[1] });
    last = index + match[0].length;
  }
  if (last < text.length || parts.length === 0) {
    parts.push({ strong: false, text: text.slice(last) });
  }
  return parts;
}
