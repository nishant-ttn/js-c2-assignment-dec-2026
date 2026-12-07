# Source documents

`data/docs/` holds 12 **synthetic stand-in documents**. They were written to match the facts, section numbers and citations in `test_questions_all.md`, because the real company documents were not available. Each file has `synthetic: true` in its front matter.

Replace them with the real documents when you have them. Keep the same filenames or keep the same `doc_id`, `team`, `date` and `version` fields. Then rebuild the index:

```bash
rm -rf data/index && python scripts/ingest.py
```

This folder is not indexed. Ingestion reads only `data/docs/`.
