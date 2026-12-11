"use client";

/**
 * The answer text and the source panel, shared by the Documents chat and the Research page:
 * numbered citations become buttons, and a button opens the cited passage beside the answer.
 */

import { type MouseEvent, useState } from "react";

import { type CitedPassage, openOriginal, originalUrl } from "../../lib/api";
import { googleClientId, signInEnabled } from "../../lib/auth";
import { answerLines, splitCitations, splitEmphasis } from "../../lib/citations";

interface AnswerMessage {
  content: string;
  citations: CitedPassage[];
}

/** Render plain answer text, with **bold** spans as <strong>. */
function EmphasisText({ text }: { text: string }) {
  return (
    <>
      {splitEmphasis(text).map((part, index) =>
        part.strong ? (
          <strong key={index}>{part.text}</strong>
        ) : (
          <span key={index}>{part.text}</span>
        ),
      )}
    </>
  );
}

/** Render one line of an answer, with each [n] marker as a button that selects that citation. */
function renderSegments(
  text: string,
  citations: CitedPassage[],
  onSelect: (citation: CitedPassage) => void,
) {
  const byId = new Map(citations.map((citation) => [citation.source_id, citation]));
  return splitCitations(text).map((segment, index) => {
    if (segment.kind === "text") {
      return <EmphasisText key={index} text={segment.text} />;
    }
    const citation = byId.get(segment.id);
    if (!citation) {
      return <span key={index}>[{segment.id}]</span>;
    }
    return (
      <button
        key={index}
        type="button"
        className="cite"
        onClick={() => onSelect(citation)}
        aria-label={`Show source ${segment.id}`}
      >
        [{segment.id}]
      </button>
    );
  });
}

/** Render an answer: headings, bullet lists, and paragraphs, with citations as buttons. */
export function AnswerText({
  message,
  onSelect,
}: {
  message: AnswerMessage;
  onSelect: (citation: CitedPassage) => void;
}) {
  return (
    <div className="answer">
      {answerLines(message.content).map((line, index) => {
        if (line.rule) {
          return <hr key={index} className="answer-rule" />;
        }
        const content = renderSegments(line.text, message.citations, onSelect);
        if (line.heading) {
          return (
            <p key={index} className={`answer-heading level-${Math.min(line.heading, 3)}`}>
              {content}
            </p>
          );
        }
        return line.bullet ? (
          <ul key={index}>
            <li>{content}</li>
          </ul>
        ) : (
          <p key={index}>{content}</p>
        );
      })}
    </div>
  );
}

/**
 * The link to the cited page of the stored original. When sign-in is on, a plain link cannot send
 * the bearer token, so a click fetches the file with it and opens that in a new tab.
 */
function OriginalLink({
  base,
  collectionId,
  citation,
}: {
  base: string;
  collectionId: string;
  citation: CitedPassage;
}) {
  const [error, setError] = useState("");
  const { passage } = citation;
  const open = (event: MouseEvent) => {
    if (!signInEnabled(googleClientId())) {
      return;
    }
    event.preventDefault();
    setError("");
    openOriginal(base, collectionId, passage.document_id, passage.page).catch((failure) =>
      setError(failure instanceof Error ? failure.message : "The original could not be opened."),
    );
  };
  return (
    <>
      <a
        className="button-secondary"
        href={originalUrl(base, collectionId, passage.document_id, passage.page)}
        target="_blank"
        rel="noopener noreferrer"
        onClick={open}
      >
        Open page {passage.page} of the original
      </a>
      {error ? <p role="alert">{error}</p> : null}
    </>
  );
}

/** Show the cited passage and a link that opens its page in the stored original. */
export function SourcePanel({
  citation,
  base,
  collectionId,
  onClose,
}: {
  citation: CitedPassage;
  base: string;
  collectionId: string;
  onClose: () => void;
}) {
  const { passage } = citation;
  return (
    <aside className="source-panel" aria-label="Source">
      <div className="source-head">
        <span className="source-number">[{citation.source_id}]</span>
        <button type="button" className="button-quiet" onClick={onClose}>
          Close
        </button>
      </div>
      <h2 className="source-file">{passage.filename}</h2>
      <p className="source-page">Page {passage.page}</p>
      <blockquote>
        <mark>{passage.text}</mark>
      </blockquote>
      <OriginalLink base={base} collectionId={collectionId} citation={citation} />
    </aside>
  );
}
