"""Build a document's summary tree once, after indexing, so summaries cover the whole document.

LlamaIndex's TreeIndex does the work: it groups SUMMARY_TREE_FANOUT consecutive nodes, summarizes
each group with the model, and repeats on the summaries until at most that many nodes are left.
Here the index's graph is read back into levels (level 1 summarizes chunks), each node with the
chunk range it covers. The tree is keyed by an identity (ordered chunk IDs and texts, model,
prompt version); a build with an identity that is already stored and ready makes no model calls.
"""

import hashlib
from dataclasses import dataclass

from llama_index.core import TreeIndex
from llama_index.core.llms import LLM
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import TextNode

from app.config.settings import Settings
from app.observability.llm_usage import llm_stage

# Bump when the prompt below changes, so stored trees are rebuilt.
PROMPT_VERSION = "3"
SUMMARY_PROMPT = PromptTemplate(
    "Summarize these consecutive parts of one document, in order. Keep what happens and who "
    "does it, every named person, place, and item, every number with its qualifier, and every "
    "outcome, decision, or reveal, especially near the end. Use only the text below; do not "
    "guess what comes before or after it.\n\nText:\n{context_str}\n\nSummary:"
)


@dataclass(frozen=True)
class TreeNode:
    """One summary node: its level, position in the level, and the chunk range it covers."""

    level: int
    position: int
    first_chunk: int
    last_chunk: int
    text: str


def tree_model(settings: Settings) -> str:
    """Return the model that writes the tree: SUMMARY_TREE_MODEL, else the small summary model."""
    return settings.summary_tree_model or settings.gemini_summary_model


def tree_identity(chunks: list[tuple[str, str]], model: str) -> str:
    """Hash the ordered chunk IDs and texts, the model, and the prompt version."""
    digest = hashlib.sha256(f"{model}\n{PROMPT_VERSION}\n".encode())
    for chunk_id, text in chunks:
        digest.update(f"{chunk_id}\n{hashlib.sha256(text.encode()).hexdigest()}\n".encode())
    return digest.hexdigest()


def build_tree(llm: LLM, texts: list[str], settings: Settings) -> list[list[TreeNode]]:
    """Return the tree's levels, bottom first. [] when there is no text or no summary is needed.

    A document with at most SUMMARY_TREE_FANOUT chunks has no summary nodes: the summary route
    answers it from its chunks.
    """
    if not texts:
        return []
    leaves = [TextNode(text=text) for text in texts]
    with llm_stage("summary_tree"):
        index = TreeIndex(
            nodes=leaves,
            llm=llm,
            summary_template=SUMMARY_PROMPT,
            num_children=settings.summary_tree_fanout,
            # Sync on purpose: LlamaIndex's async path keeps only the first character of each
            # summary (it indexes the reply string as if it were a (text, prompt) pair).
            use_async=False,
        )
    return _levels(index, [leaf.node_id for leaf in leaves])


def _levels(index: TreeIndex, leaf_ids: list[str]) -> list[list[TreeNode]]:
    """Read the index graph into levels of nodes, each with the chunk range it covers."""
    graph = index.index_struct
    spans = {node_id: (position, position) for position, node_id in enumerate(leaf_ids)}
    depth = dict.fromkeys(leaf_ids, 0)
    levels: dict[int, list[TreeNode]] = {}
    for _, node_id in sorted(graph.all_nodes.items()):
        children = graph.node_id_to_children_ids.get(node_id)
        if not children:
            continue
        spans[node_id] = (spans[children[0]][0], spans[children[-1]][1])
        depth[node_id] = depth[children[0]] + 1
        text = index.docstore.get_node(node_id).get_content()
        nodes = levels.setdefault(depth[node_id], [])
        nodes.append(TreeNode(depth[node_id], len(nodes), *spans[node_id], text.strip()))
    return [levels[level] for level in sorted(levels)]


def choose_level(level_sizes: dict[int, int], max_nodes: int) -> int | None:
    """Return the most detailed level with at most max_nodes nodes, else the top level."""
    if not level_sizes:
        return None
    fitting = [level for level, size in level_sizes.items() if size <= max_nodes]
    return min(fitting) if fitting else max(level_sizes)
