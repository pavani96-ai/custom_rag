-- Clean up a collection's table data and its access role when the collection is deleted.
--
-- Runs BEFORE DELETE on collections, while dataset_tables still lists the collection's tables
-- (the foreign-key cascade removes those rows afterwards). It drops the ds tables (main and
-- child), then the role rag_c_<collection id hex>: DROP OWNED BY revokes the role's grants
-- (USAGE on ds, SELECT on tables) so DROP ROLE can succeed; DROP ROLE also removes the
-- rag_readonly membership. Everything runs in the deleting transaction, so a rollback keeps
-- the tables and the role. SECURITY INVOKER (the default): the deleting role needs CREATEROLE
-- and ADMIN on the collection role, which the app role has because it created the role.

CREATE FUNCTION drop_collection_data() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    dataset_table TEXT;
    role_name TEXT := 'rag_c_' || replace(OLD.id::text, '-', '');
BEGIN
    FOR dataset_table IN
        SELECT c.table_name FROM dataset_child_tables c
        JOIN dataset_tables d ON d.id = c.dataset_id
        WHERE d.collection_id = OLD.id
        UNION ALL
        SELECT table_name FROM dataset_tables WHERE collection_id = OLD.id
    LOOP
        EXECUTE format('DROP TABLE IF EXISTS ds.%I', dataset_table);
    END LOOP;
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = role_name) THEN
        EXECUTE format('DROP OWNED BY %I', role_name);
        EXECUTE format('DROP ROLE %I', role_name);
    END IF;
    RETURN OLD;
END
$$;

CREATE TRIGGER collections_drop_data
BEFORE DELETE ON collections
FOR EACH ROW EXECUTE FUNCTION drop_collection_data();
