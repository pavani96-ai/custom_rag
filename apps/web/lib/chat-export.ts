/** Turns a conversation into a Markdown file the user can download and keep. */

import type { ChatMessage } from "./api";

/** List each cited source of one answer as "[n] file, page p". */
function sourceLines(message: ChatMessage): string[] {
  return message.citations.map(
    (citation) =>
      `- [${citation.source_id}] ${citation.passage.filename}, page ${citation.passage.page}`,
  );
}

/** One saved conversation: its title and messages in order. */
export interface ExportedChat {
  title: string;
  messages: ChatMessage[];
}

/** Render one message as a Markdown section under a heading of the given level. */
function messageSection(message: ChatMessage, level: number): string {
  const hashes = "#".repeat(level);
  if (message.role === "user") {
    return `${hashes} Question\n\n${message.content.trim()}`;
  }
  const sources = sourceLines(message);
  const tail = sources.length > 0 ? `\n\n**Sources**\n\n${sources.join("\n")}` : "";
  return `${hashes} Answer\n\n${message.content.trim()}${tail}`;
}

/** Render a titled chat, with its title at `level` and its messages one level below. */
function chatSection(chat: ExportedChat, level: number): string {
  const sections = chat.messages.map((message) => messageSection(message, level + 1));
  return `${"#".repeat(level)} ${chat.title.trim() || "Conversation"}\n\n${sections.join("\n\n")}`;
}

/** Build the whole conversation as Markdown, titled and in message order. */
export function conversationMarkdown(title: string, messages: ChatMessage[]): string {
  return `${chatSection({ title, messages }, 1)}\n`;
}

/** Build every chat of a collection as one Markdown file, one section per chat. */
export function allChatsMarkdown(collectionTitle: string, chats: ExportedChat[]): string {
  const heading = `# ${collectionTitle.trim() || "Collection"}: all chats`;
  const sections = chats.map((chat) => chatSection(chat, 2));
  return `${[heading, ...sections].join("\n\n")}\n`;
}

/**
 * Run `task` on every item with at most `limit` running at once, keeping the input order.
 * `onDone` gets the count finished so far, for a progress label.
 */
export async function mapWithLimit<T, R>(
  items: T[],
  limit: number,
  task: (item: T) => Promise<R>,
  onDone: (finished: number) => void = () => undefined,
): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  let finished = 0;
  /** Take the next unclaimed item until none are left. */
  async function worker(): Promise<void> {
    while (next < items.length) {
      const index = next;
      next += 1;
      results[index] = await task(items[index]);
      finished += 1;
      onDone(finished);
    }
  }
  const workers = Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, worker);
  await Promise.all(workers);
  return results;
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
