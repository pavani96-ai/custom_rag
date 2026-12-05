"""Check a model-written SELECT before it runs on PostgreSQL, and turn it into runnable SQL.

The guard lets through only what a table question needs: one SELECT (or a UNION, INTERSECT, or
EXCEPT of SELECTs) over the tables chosen for this question, using functions on an allowlist,
with earlier step values as bound parameters. The model writes the short table names it was
shown (t, orders, orders_items); the guard rewrites them to the stored ds tables, so the model
never sees, and cannot name, any other table. This is the first of two checks: the collection
role (see access) also refuses any table outside the collection.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

DIALECT = "postgres"
SCHEMA = "ds"
TOP_LEVEL = (exp.Select, exp.Union, exp.Intersect, exp.Except)
WRITES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.TruncateTable,
    exp.Grant,
    exp.Command,
    exp.Into,
    exp.Set,
)
# Functions a table question needs, by sqlglot's name for them. Anything else is refused,
# including query_to_xml, set_config, pg_sleep, pg_read_file, dblink, and current_setting.
ALLOWED_FUNCTIONS = frozenset(
    {
        "ABS", "AGE", "ARRAY_AGG", "AVG", "CASE", "CAST", "CEIL", "COALESCE", "CONCAT", "CORR",
        "COUNT", "CUME_DIST", "CURRENT_DATE", "CURRENT_TIMESTAMP", "DATE_FROM_PARTS",
        "DENSE_RANK", "EXISTS", "EXP", "EXTRACT", "FIRST_VALUE", "FLOOR", "GREATEST",
        "GROUP_CONCAT", "IF", "LAG", "LAST_VALUE", "LEAD", "LEAST", "LEFT", "LENGTH", "LN",
        "LOGICAL_AND", "LOGICAL_OR", "LOWER", "MAX", "MEDIAN", "MIN", "MODE", "NTILE",
        "NULLIF", "PERCENTILE_CONT", "PERCENTILE_DISC", "PERCENT_RANK", "POWER", "RANK",
        "REPLACE", "RIGHT", "ROUND", "ROW_NUMBER", "SIGN", "SPLIT_PART", "SQRT", "STARTS_WITH",
        "STDDEV", "STDDEV_POP", "STDDEV_SAMP", "STR_POSITION", "SUBSTRING", "SUM",
        "TIMESTAMP_TRUNC", "TIME_TO_STR", "TRIM", "TRUNC", "UPPER", "VARIANCE", "VARIANCE_POP",
    }
)


class UnsafeQueryError(ValueError):
    """The model's SQL is not allowed. The message is sent back to the model for a retry."""


@dataclass(frozen=True)
class GuardedQuery:
    """SQL ready for psycopg, with %(name)s placeholders, and the parameter names it uses."""

    sql: str
    params: tuple[str, ...]


def guard(text: str, tables: Mapping[str, str], params: Mapping[str, object]) -> GuardedQuery:
    """Check the model's SQL and return it rewritten for PostgreSQL.

    tables maps each short name shown to the model to its stored table in ds. params holds
    the values the SQL may name as $name. Raises UnsafeQueryError for anything else.
    """
    statement = _one_statement(text)
    _check_shape(statement)
    _check_functions(statement)
    _check_tables(statement, tables)
    used = _check_params(statement, params)
    rewritten = statement.transform(lambda node: _stored_table(node, tables))
    return GuardedQuery(sql=_with_placeholders(rewritten, used), params=used)


def _one_statement(text: str) -> exp.Expression:
    """Parse the text and return its only statement."""
    try:
        statements = [s for s in sqlglot.parse(text, dialect=DIALECT) if s is not None]
    except ParseError as error:
        raise UnsafeQueryError(f"The SQL does not parse: {error}") from error
    if len(statements) != 1:
        raise UnsafeQueryError(f"Write exactly one statement, not {len(statements)}.")
    return statements[0]


def _check_shape(statement: exp.Expression) -> None:
    """Allow one read-only SELECT: no writes, SELECT INTO, row locks, or settings anywhere."""
    if not isinstance(statement, TOP_LEVEL):
        raise UnsafeQueryError("Write a SELECT statement only.")
    for node in statement.walk():
        if isinstance(node, WRITES):
            raise UnsafeQueryError(f"{node.key.upper()} is not allowed; write a SELECT only.")
        if isinstance(node, exp.Select) and node.args.get("locks"):
            raise UnsafeQueryError("Row locks (FOR UPDATE, FOR SHARE) are not allowed.")


def _check_tables(statement: exp.Expression, tables: Mapping[str, str]) -> None:
    """Allow only the listed table names and the query's own CTE names, unqualified."""
    ctes = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
    clashes = sorted(ctes & set(tables))
    if clashes:
        raise UnsafeQueryError(f"Give the WITH query a name that is not a table: {clashes[0]}.")
    for table in statement.find_all(exp.Table):
        name = table.name.lower()
        if table.db or table.catalog:
            raise UnsafeQueryError(f"Use the table names listed, without a schema: {table.sql()}.")
        if name not in tables and name not in ctes:
            listed = ", ".join(sorted(tables))
            raise UnsafeQueryError(f"Unknown table {table.name}. Use only: {listed}.")


def _check_functions(statement: exp.Expression) -> None:
    """Allow only functions on the allowlist. Operators such as AND and + are not functions."""
    for func in statement.find_all(exp.Func):
        if isinstance(func, (exp.Binary, exp.Connector)):
            continue
        name = func.name if isinstance(func, exp.Anonymous) else func.sql_name()
        if name.upper() not in ALLOWED_FUNCTIONS:
            raise UnsafeQueryError(f"The function {name} is not allowed.")


def _check_params(statement: exp.Expression, params: Mapping[str, object]) -> tuple[str, ...]:
    """Return the $name parameters the SQL uses, refusing names that are not step values."""
    used: list[str] = []
    for node in statement.find_all(exp.Parameter):
        name = node.name
        if name not in params:
            known = ", ".join(f"${key}" for key in params) or "none"
            raise UnsafeQueryError(f"Unknown parameter ${name}. Known parameters: {known}.")
        if name not in used:
            used.append(name)
    return tuple(used)


def _stored_table(node: exp.Expression, tables: Mapping[str, str]) -> exp.Expression:
    """Replace a listed short table name with its ds table, keeping the short name as alias."""
    if not isinstance(node, exp.Table) or node.name.lower() not in tables:
        return node
    alias = node.args.get("alias") or exp.TableAlias(this=exp.to_identifier(node.name))
    return exp.Table(
        this=exp.to_identifier(tables[node.name.lower()], quoted=True),
        db=exp.to_identifier(SCHEMA),
        alias=alias,
    )


def _with_placeholders(statement: exp.Expression, used: tuple[str, ...]) -> str:
    """Render the SQL with psycopg %(name)s placeholders; literal % signs are doubled."""
    tokens = {name: f"param_{uuid.uuid4().hex}" for name in used}
    marked = statement.transform(lambda node: _marked_param(node, tokens))
    text = marked.sql(dialect=DIALECT).replace("%", "%%")
    for name, token in tokens.items():
        text = text.replace(token, f"%({name})s")
    return text


def _marked_param(node: exp.Expression, tokens: Mapping[str, str]) -> exp.Expression:
    """Replace a $name parameter with its unique marker word."""
    if isinstance(node, exp.Parameter) and node.name in tokens:
        return exp.Var(this=tokens[node.name])
    return node
