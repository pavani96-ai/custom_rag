-- Per-collection read access for model-written table SQL, and child tables for nested cells.
--
-- Each collection gets a NOLOGIN role rag_c_<collection id hex> that can SELECT only that
-- collection's dataset tables. rag_readonly loses its blanket SELECT on ds and is a member of
-- every collection role WITH INHERIT FALSE, SET TRUE: it reads nothing in ds by itself and must
-- SET ROLE into one collection first. A SELECT naming another collection's table is then refused
-- by PostgreSQL ("permission denied"), whatever the model wrote. Needs PostgreSQL 16+.
--
-- dataset_child_tables records the child tables that ingest writes for list and record cells
-- (one per nested column, joined to the main table on source_row).

CREATE TABLE dataset_child_tables (
    table_name TEXT PRIMARY KEY,
    dataset_id UUID NOT NULL REFERENCES dataset_tables (id) ON DELETE CASCADE,
    column_name TEXT NOT NULL,
    -- dict, dict_list, or value_list: how the nested cells were shaped.
    shape TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    columns JSONB NOT NULL,
    UNIQUE (dataset_id, column_name)
);

GRANT SELECT ON dataset_child_tables TO rag_readonly;

ALTER DEFAULT PRIVILEGES IN SCHEMA ds REVOKE SELECT ON TABLES FROM rag_readonly;
REVOKE SELECT ON ALL TABLES IN SCHEMA ds FROM rag_readonly;

-- Backfill: one role per collection that already has datasets, with SELECT on its tables.
DO $$
DECLARE
    dataset RECORD;
    role_name TEXT;
BEGIN
    FOR dataset IN SELECT collection_id, table_name FROM dataset_tables LOOP
        role_name := 'rag_c_' || replace(dataset.collection_id::text, '-', '');
        IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = role_name) THEN
            EXECUTE format('CREATE ROLE %I NOLOGIN', role_name);
            EXECUTE format('GRANT USAGE ON SCHEMA ds TO %I', role_name);
            EXECUTE format(
                'GRANT %I TO rag_readonly WITH INHERIT FALSE, SET TRUE', role_name
            );
        END IF;
        EXECUTE format('GRANT SELECT ON ds.%I TO %I', dataset.table_name, role_name);
    END LOOP;
END
$$;
