-- A deleted collection takes its paper registry rows with it (owner, 2026-12-11). agents.papers is
-- in its own schema, written only by role agents_rw, so the API cannot delete from it. A trigger
-- function owned by the migration role does it instead: the API still gets no access to the
-- table, and the cleanup is atomic with the delete (also for the retention task).

CREATE FUNCTION public.forget_collection_papers() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    DELETE FROM agents.papers WHERE collection_id = OLD.id;
    RETURN OLD;
END;
$$;

REVOKE ALL ON FUNCTION public.forget_collection_papers() FROM PUBLIC;

CREATE TRIGGER collections_forget_papers
    AFTER DELETE ON public.collections
    FOR EACH ROW EXECUTE FUNCTION public.forget_collection_papers();

-- Rows whose collection is already gone (deleted before this trigger existed).
DELETE FROM agents.papers p
WHERE NOT EXISTS (SELECT 1 FROM public.collections c WHERE c.id = p.collection_id);
