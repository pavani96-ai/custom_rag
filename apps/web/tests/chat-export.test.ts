/**
 * Unit tests for exporting a conversation as Markdown and for deleting one.
 * fetch is replaced with a stub, so no network calls are made.
 */

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { deleteConversation, type ChatMessage } from "../lib/api";
import { conversationMarkdown, exportFileName } from "../lib/chat-export";

const realFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = realFetch;
});

const question: ChatMessage = {
  id: "1",
  role: "user",
  content: "What is the rate?",
  citations: [],
  created_at: "",
};

const answer: ChatMessage = {
  id: "2",
  role: "assistant",
  content: "It is 6.2% [1].",
  citations: [
    {
      source_id: 1,
      rerank_score: 1,
      passage: {
        chunk_id: "c",
        document_id: "d",
        filename: "pub15.pdf",
        page: 4,
        text: "6.2%",
        score: 1,
      },
    },
  ],
  created_at: "",
};

test("conversationMarkdown lists questions, answers, and each answer's sources", () => {
  assert.equal(
    conversationMarkdown("Tax rates", [question, answer]),
    "# Tax rates\n\n## Question\n\nWhat is the rate?\n\n## Answer\n\nIt is 6.2% [1]." +
      "\n\n**Sources**\n\n- [1] pub15.pdf, page 4\n",
  );
});

test("exportFileName makes a safe slug and falls back when the title is empty", () => {
  assert.equal(exportFileName("Summarize irs_pub15_2026.pdf."), "summarize-irs-pub15-2026-pdf.md");
  assert.equal(exportFileName("???"), "conversation.md");
});

test("deleteConversation sends DELETE and raises the server's detail on failure", async () => {
  const calls: { url: string; method?: string }[] = [];
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    calls.push({ url, method: init?.method });
    return new Response(null, { status: 204 });
  }) as typeof fetch;
  await deleteConversation("http://api", "c1", "v1");
  assert.deepEqual(calls, [
    { url: "http://api/collections/c1/conversations/v1", method: "DELETE" },
  ]);

  globalThis.fetch = (async () =>
    new Response(JSON.stringify({ detail: "Unknown conversation." }), {
      status: 404,
      headers: { "content-type": "application/json" },
    })) as typeof fetch;
  await assert.rejects(deleteConversation("http://api", "c1", "v1"), /Unknown conversation/);
});
