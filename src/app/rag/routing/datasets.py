"""List the structured sheets in a collection for the question router."""

from collections import Counter
from pathlib import PurePath
from uuid import UUID

from app.db.database import AsyncDb
from app.rag.structured.table_ingest import MAIN_TABLE, safe_name
from app.schema.models import DatasetSummary


async def list_datasets(db: AsyncDb, collection_id: UUID) -> list[DatasetSummary]:
    """Return every stored sheet in the collection, ordered by file and sheet name."""
    rows = await db.query(
        """
        SELECT dt.table_name, dt.sheet_name, d.filename, dt.columns
        FROM dataset_tables dt
        JOIN documents d ON d.id = dt.document_id
        WHERE dt.collection_id = %s AND d.status = 'ready'
        ORDER BY d.filename, dt.sheet_name
        """,
        (collection_id,),
    )
    return [
        DatasetSummary(
            table_name=row["table_name"], sheet_name=row["sheet_name"], filename=row["filename"],
            columns=[column["label"] for column in row["columns"]],
        )
        for row in rows
    ]


def table_aliases(datasets: list[DatasetSummary]) -> list[str]:
    """Name each dataset for SQL that joins several: the file name, plus the sheet when a file
    has more than one (staff_stores). Names are unique, safe identifiers, and never t.
    """
    per_file = Counter(dataset.filename for dataset in datasets)
    aliases: list[str] = []
    for dataset in datasets:
        base = safe_name(PurePath(dataset.filename).stem)
        if per_file[dataset.filename] > 1:
            base = f"{base}_{safe_name(dataset.sheet_name)}"
        alias = f"{base}_table" if base == MAIN_TABLE else base
        while alias in aliases:
            alias = f"{alias}_{len(aliases) + 1}"
        aliases.append(alias)
    return aliases
