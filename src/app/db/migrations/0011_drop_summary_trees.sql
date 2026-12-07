-- Summaries no longer use a stored summary tree (owner's decision, 2026-12-07): summary questions
-- read every chunk of the document with LlamaIndex SummaryIndex and tree_summarize at question
-- time. Drop the tree tables created in 0010 (nodes first; they reference summary_trees).
DROP TABLE IF EXISTS summary_tree_nodes;
DROP TABLE IF EXISTS summary_trees;
