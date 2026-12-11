---
name: add-settings-field
description: Use when a feature needs a new config value, environment variable, timeout, limit, or secret, or when code is about to read os.environ directly.
disable-model-invocation: true
---

# Add a settings field

## Overview

All config comes from `src/app/config/settings.py`. No scattered `os.environ` reads. Secrets come from environment variables, never from code.

## Steps

1. Add the field to `Settings` with a type, a default that is safe locally, `validation_alias="UPPER_NAME"` like its neighbors, and a short comment. Use Pydantic constraints (`ge`, `le`, patterns) so bad values fail at startup.
2. Add the variable name with a placeholder to `.env.example`. Never commit `.env`.
3. Read the value through the settings object (`get_settings()` or passed in).
4. Test in `src/tests/`: set the env var with `monkeypatch` and check the parsed value, plus one rejected value.

## Rules

- No hardcoded project IDs, regions, keys, or URLs. Give each a name in settings.
- Keep time limits, token caps, and step caps in settings, so they change without a code edit.
