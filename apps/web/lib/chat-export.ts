/** Turns a conversation into a Markdown file the user can download and keep. */

import type { ChatMessage } from "./api";

/** List each cited source of one answer as "[n] file, page p". */
function sourceLines(message: ChatMessage): string[] {
  return message.citations.map(
    (citation) =>
      `- [${citation.source_id}] ${citation.passage.filename}, page ${citation.passage.page}`,
  );
}

/** Render one message as a Markdown section, with its sources after an answer. */
function messageSection(message: ChatMessage): string {
  if (message.role === "user") {
    return `## Question\n\n${message.content.trim()}`;
  }
  const sources = sourceLines(message);
  const tail = sources.length > 0 ? `\n\n**Sources**\n\n${sources.join("\n")}` : "";
  return `## Answer\n\n${message.content.trim()}${tail}`;
}

/** Build the whole conversation as Markdown, titled and in message order. */
export function conversationMarkdown(title: string, messages: ChatMessage[]): string {
  const sections = messages.map(messageSection);
  return `# ${title.trim() || "Conversation"}\n\n${sections.join("\n\n")}\n`;
}

/** A safe file name for the download, built from the conversation title. */
export function exportFileName(title: string): string {
  const slug = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
  return `${slug || "conversation"}.md`;
}
