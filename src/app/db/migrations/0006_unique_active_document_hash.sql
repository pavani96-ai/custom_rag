-- One unfailed document per collection and content hash. Two identical uploads that race past
-- the lookup lose at insert time and reuse the document the winner created. Failed documents
-- are excluded so a retry can index the same bytes again.
CREATE UNIQUE INDEX documents_active_hash_uq
    ON documents (collection_id, content_hash)
    WHERE status <> 'failed';
