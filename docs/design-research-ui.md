# Research mode: web design (QueryMesh)

Status: designed and built 2026-12-09 (first version); not accepted. Plan: [plan.md](plan.md),
QueryMesh milestone 6. Contracts: [architecture.md](architecture.md), "QueryMesh agents".

## What the user sees

One web app, three workspaces over the same collection, chosen from a dark menu down the left
side of every page (owner, 2026-12-10, from a mockup): **Unified ask** (`/ask`), **Custom RAG**
(the Documents chat, `/chat`) and **Query Mesh** (Research, `/research`), each with
`?collection=<id>`. Under WORKSPACES the same menu lists the collections (a click opens the same
workspace for that collection; "+ New collection" returns to the home page). The menu is
`components/studio-shell.tsx`; it replaced the Documents/Research tab pair. Colours: warm paper
background, charcoal text and buttons, teal for the custom RAG and indigo for QueryMesh. The
sketch below predates the menu: read its left column as the page's own session sidebar.

```
+---------------------+--------------------------------------------------+----------------+
| Evidence desk       |  Research                                        | [1] raptor.pdf |
| All collections     |  QueryMesh searches this collection, keeps the   | Page 7         |
| arXiv cs.CL         |  passages that answer your question, searches    |                |
|                     |  again when they do not, then writes a cited     | "RAPTOR builds |
| [Documents][Research]|  answer.                                         |  a tree by ..."|
|                     |                                                  |                |
| [ New question ]    |  You asked                                       | [Open page 7 ] |
|                     |  How does RAPTOR differ from Self-RAG?           |                |
| This session        |                                                  |                |
|                     |  Researching                          12.4 s     |                |
|                     |   o  Searched: 8 passages    [........]          |                |
|                     |   |  Checked: kept 3 of 8    [###.....]          |                |
|                     |   o  Searched again with a new question          |                |
|                     |   |  Checked: kept 5 of 11   [#####......]       |                |
|                     |   o  Writing the answer                          |                |
|                     |                                                  |                |
|                     |  Answer                                          |                |
|                     |  RAPTOR clusters chunks into a tree [1] while    |                |
|                     |  Self-RAG trains reflection tokens [2] ...       |                |
|                     |                                                  |                |
|                     |  [ Ask a research question ............ ] [ Ask ] |                |
+---------------------+--------------------------------------------------+----------------+
```

## Run trail

The answer is written as a whole after the checks, so Research has no word-by-word stream. The
run is shown as a trail instead: a thread down the left with a node per step, added as each graph
step finishes. Searches and grades carry a tally: one small square per passage found, filled with
the marker yellow when the grader kept it. Yellow keeps its one meaning in the app, evidence that
can be cited, so a run reads at a glance: wide and mostly empty means a loose search, a rewrite
line followed by more filled squares means the second search helped.

| Step (graph node) | Line | Tally |
|---|---|---|
| retrieve | Searched: N passages | N squares, none filled |
| grade | Checked: kept K of N | N squares, K filled |
| rewrite | Searched again with a new question | none |
| synthesize | Writing the answer (running only) | none |

The running step is an open node that pulses, and the run shows a clock; finished steps are
solid nodes. When the answer arrives the run folds into one line (the last grade's tally and the
time) that opens to the full trail. No checkmarks, no cards: the thread is the structure. Before
the first event the line reads "Starting the research run".

## States

- **Empty:** the lead text above and three example questions the user can click to fill the box
  (not sent).
- **Running:** the question and a timeline; the send button reads "Researching" and is disabled.
- **Answered:** the answer with `[n]` buttons; each opens the source panel with the passage text,
  file, page, and a link to the original page. A collapsed "Research run" line shows steps and
  time.
- **Limited:** a note under the answer when a cap stopped the run ("This run stopped at its
  rewrite limit; the answer uses the passages found so far."). The note text comes from the
  service, not the browser.
- **Nothing found:** the service's text ("No passages in this collection match the question."),
  no citations.
- **Error:** the message in an alert under the box, the question back in the box (as in chat).
- **Service not reachable:** the same alert with the service's message; Documents mode still works.

## Accessibility and style

Same tokens as chat (fonts, colors, focus rings). The trail is an ordered list; the running
step has `aria-current="step"`; the running run sits in a polite live region; each tally is an
image with a label ("kept 3 of 8"), and its squares differ in fill and border, not color alone.
The pulse stops under `prefers-reduced-motion`. Citation buttons keep
their `aria-label`. No color alone carries state: each state also has a different mark and text.

## Unified ask

The **Unified ask** workspace (`/ask?collection=<id>`, `app/ask/page.tsx`), puts the two modes side by side
for one question (owner, 2026-12-10; adapted from a mockup). One box sends the question to both at
the same time, and each side keeps its own answer; the two are not merged (a merged answer would be
one more model call).

- **Custom RAG card:** `POST /collections/{id}/ask?include_sql=true` (the router, so a table
  question runs SQL). Shows the route that answered (`routeLabel`), the cited files and pages, and
  the SQL the model wrote. Not streamed.
- **Query Mesh card:** the same run trail as Research (`components/run-trail.tsx`) and the papers
  its answer cited.
- **Answers:** each side's text with `[n]` buttons that open the shared source panel, then
  "Sources: N via RAG, M via Mesh" and the time of the slower side.
- **One side failing** shows its message in its own card; the other side still answers.
- **Kept in the tab, not on the server (owner, 2026-12-11):** the finished runs (question, steps,
  answer and the cited passages, latest 20) and the conversation ID are kept per collection in the
  tab's sessionStorage, so a reload or a move to another page shows the earlier answers instead of
  asking the model again, and the screen matches what QueryMesh remembers. A run still working is
  not kept. "New question" clears them for the collection; sign-out clears every collection's.
  They go when the tab closes. The conversation ID is shared with the Unified ask page, the runs
  are not. This replaces the earlier rule that answers are not saved.

Left out of the mockup because the backend has no data for it: the Auto route / Vector / Keyword /
Graph chips and the weight bar (the API sends no per-question weights), a single merged answer,
and the Research and Write-back steps of the mesh list (they need Discovery). OpenSearch is gone.

## Contract

The web app calls the QueryMesh gateway (`NEXT_PUBLIC_QUERYMESH_URL`, default
`http://127.0.0.1:8100`), never the RAG API for research:

`POST /query/stream` with `{ "query": string, "collection_id": uuid }`, answered as server-sent
events, the same framing as chat:

| Event | Data |
|---|---|
| `status` | `{ "step": "start" \| "retrieve" \| "grade" \| "rewrite", "text": string, "next": step, "found": int \| null, "kept": int \| null }` (a finished step and the one that runs next; `text` is counts only) |
| `done` | `{ "answer": string, "citations": [{ "marker", "chunk_id", "document_id", "filename", "page", "text" }], "limited_by": string \| null, "trace_id": string }` |
| `error` | `{ "detail": string }` |

`text` in a citation is the passage the answer cites, so the source panel needs no second call.
Passage and answer text is data, never markup: the browser renders it as text.

## Not in this version

- **Saved history.** QueryMesh stores none (owner, 2026-12-09), and the RAG has no route to save an
  agent-written turn yet; the sidebar lists this browser session's questions only.
- **Sign-in.** The gateway has no auth locally; milestone 7 adds the same sign-in as the RAG.
- **Discovery.** A "fetch new papers" step joins the timeline when the grader asks for new papers
  (built 2026-12-10): the `status` event has `step` "discover", with the text "Added N new papers
  from arXiv" (singular for one) or "No new papers found on arXiv". Ingesting a paper takes tens of seconds, so this
  step can be the longest one in a run.
