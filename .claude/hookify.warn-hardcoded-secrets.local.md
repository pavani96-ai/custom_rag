---
name: warn-hardcoded-secrets
enabled: true
event: file
conditions:
  - field: new_text
    operator: regex_match
    pattern: (?i)(api[_-]?key|secret|token|password)\s*[=:]\s*["'][^"'\s]{8,}["']
---

⚠️ **Possible hardcoded secret detected**

This edit appears to put a key, token, or password directly in code.

**Why this matters:** project rules say secrets come from environment variables through the settings module, never from source code or committed files.

**Do instead:** read the value from settings (`settings.<name>`), and add a placeholder name to `.env.example`. Never commit `.env`.
