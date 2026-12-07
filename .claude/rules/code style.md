# Code Style

- Python names use snake_case (functions, variables, modules).
- All functions must have a docstring (Python) or JSDoc comment (JavaScript/TypeScript).
- Maximum line length is 100 characters.
- Pack function parameters onto as few lines as fit in 100 characters, not one parameter per
  line:

  ```python
  def ranked_chunk_ids(
      store: PropertyGraphStore, seeds: list[str], collection_id: str, document_ids: list[str],
      limit: int, multihop: bool,
  ) -> list[tuple[str, float]]:
  ```

  Do not run `ruff format`: it puts one parameter per line. `ruff check` still enforces the
  line length.
- Use type hints on all Python functions.
- Read config from environment variables through the single settings module.
- Never hardcode secrets, project IDs, or regions.
- Keep logic simple. Split steps into small, named helper functions. No deeply nested code.
  Prefer clear code over clever code.
