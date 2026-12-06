---
name: bug-first-report
description: Use whenever a run, eval, test, build or log shows an error, failed row, 5xx, traceback, or a result that looks wrong. Tells the owner about the bug first, before any progress or results.
---

# Report bugs first

When anything looks broken, the first thing in the reply is the bug. Progress, scores and
next steps come after.

1. **Check before reporting progress.** For any eval or long run, count rows with an `error`
   field, grep the API log for `5xx`, `Traceback` and `guardrail_failed`, and compare the
   first error message across rows. Do this on every status check, not only when asked.
2. **Open the reply with the bug.** One short paragraph: what failed, how many rows or
   requests, the real cause from the log (not just the status code), and whether the results
   so far are still valid.
3. **Say what you did about it.** Stopped the run, fixed it, or waiting on the owner (for
   example a provider balance or key). Never keep a run going that cannot be graded.
4. **Then give progress.** Only after the bug paragraph.
5. **Never bury or soften it.** No "mostly fine". If the results are invalid, say so.
6. **Do not spend more to find out.** Read logs and partial files; make no new model calls.
