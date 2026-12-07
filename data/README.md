# Source documents

`data/docs/` holds the 12 company documents provided for the assignment (handbook, policies, runbooks and finance guidelines), as Markdown. They are committed to the repository.

To change them, keep the same filenames or keep the same `doc_id`, `team`, `date` and `version` fields. Then rebuild the index:

```bash
rm -rf data/index && python scripts/ingest.py
```

This folder is not indexed. Ingestion reads only `data/docs/`.
