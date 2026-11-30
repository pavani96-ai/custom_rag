-- Rolling summary of older turns. It is derived from messages and can be rebuilt from them.
-- summarized_through_seq is the last message sequence number folded into the summary.
ALTER TABLE conversations
    ADD COLUMN summary TEXT NOT NULL DEFAULT '',
    ADD COLUMN summarized_through_seq INTEGER NOT NULL DEFAULT 0;
