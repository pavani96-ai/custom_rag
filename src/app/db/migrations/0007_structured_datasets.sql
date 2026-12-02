-- Structured datasets: each sheet of a CSV, XLSX, XLS, or JSON upload becomes a typed table in
-- the ds schema. dataset_tables records the schema, row count, and import warnings per sheet.
-- rag_readonly can only SELECT; the app writes through its own role.
CREATE SCHEMA IF NOT EXISTS ds;

CREATE TABLE dataset_tables (
    id UUID PRIMARY KEY,
    collection_id UUID NOT NULL REFERENCES collections (id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    sheet_name TEXT NOT NULL,
    table_name TEXT NOT NULL UNIQUE,
    row_count INTEGER NOT NULL,
    columns JSONB NOT NULL,
    warnings JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, sheet_name)
);

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag_readonly') THEN
        CREATE ROLE rag_readonly NOLOGIN;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA ds TO rag_readonly;
GRANT SELECT ON dataset_tables TO rag_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA ds GRANT SELECT ON TABLES TO rag_readonly;
