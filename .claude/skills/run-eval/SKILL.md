---
name: run-eval
description: Build the eval dataset from every allowed file in docs/demo-docs (OCR for scanned PDFs) and score the running API. Costs paid Gemini, Jina, and Document AI calls.
disable-model-invocation: true
model: haiku
effort: low
---

1. Confirm `make up` is running and the API answers on 127.0.0.1:8000.
2. Confirm `COLLECTION_ID` points at a collection that holds the files in `docs/demo-docs`. Ask the user if it does not.
3. Run `make eval-dataset`. It reads every file in `docs/demo-docs` whose extension is in `ALLOWED_EXTENSIONS`. Docling parses layout-rich files, and a PDF with no text layer goes to Document AI OCR. Files with no text are skipped and named in the output.
4. Run `make eval-run COLLECTION_ID=<uuid>`.
5. Report the metric averages, the number of questions, any skipped files, and any failed questions. Do not edit files.
