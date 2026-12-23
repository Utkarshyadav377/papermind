# PaperMind · Phase 1

A single-host arXiv ingestion worker for Python 3.11+ on macOS or Linux. It uses the standard library and SQLite. Run from the project root with a persistent local data directory.

## First collection

Set a real operator contact in your environment. Replace the example address below.

```sh
export PAPERMIND_CONTACT='operator@example.org'
python3 -m papermind sync --category cs.CL --topic "language models" --initial 100
python3 -m papermind export > papers.jsonl
python3 -m papermind export --history > versions.jsonl
```

Use either filter alone or combine them with AND. A topic is a quoted phrase across all searchable fields. Category matches include cross-listings. The exported category is the primary category. Each JSON line includes the requested fields plus abstract, categories, UTC timestamps, relative PDF path, download attempts and last error. Year comes from the original publication date.

## Approved PDFs

By default the worker only saves metadata. After verifying permission for your intended use, create permissions.txt with one **exact versioned ID** per line. For example, if approved, enter `2106.09685v2`. Blank lines and comments starting with # are allowed. Keep your permission evidence separately. Each revision needs its own approval.

```sh
python3 -m papermind download --permissions permissions.txt
```

This processes matching versions already in the database across all searches. Unknown IDs wait for discovery. Removing an entry prevents future downloads and leaves existing files untouched. The worker streams up to 64 MiB per PDF, checks header, length when supplied and EOF, then renames the temporary file into data/pdfs. Treat PDFs as untrusted input. These checks do not validate the full document.

## Scheduled updates

```sh
python3 -m papermind sync --category cs.CL --topic "language models" --permissions permissions.txt --interval 86400
```

Omit the permissions option for metadata only. The foreground worker runs immediately, then waits the specified seconds after each run. Use a process supervisor for reboot recovery, or schedule a one-shot sync without --interval using cron. Set the working directory and contact in the service environment. One-shot commands return nonzero on failure. Monitor stderr for errors in continuous mode.

* The first run saves up to the newest 100 results by default. Subsequent runs page backwards by update time through a 24-hour overlap with the previous high-water mark. They can exceed the initial count. Use --full for a reconciliation scan of a narrow query, including older results. Scans exceeding 30,000 results fail without advancing the checkpoint.
* Each search has its own checkpoint in data/papers.sqlite3. Pages commit independently. A failed search leaves the prior checkpoint intact. arXiv results can shift during pagination or appear late. Periodically reconcile narrow searches. Only versions observed while matching a search are retained. The API does not return every historical revision in a search.
* The global key is arXiv ID plus numeric version. Repeated observations refresh metadata and preserve download status. Export selects the highest observed revision per ID unless --history is used. Distinct IDs with similar content remain separate.
* Status progresses from metadata_only to downloading and then completed or failed. Attempts count download jobs. Each job has up to four HTTP attempts for transient failures with exponential backoff, jitter and Retry-After handling. Rerun with the same permissions to recover failed or interrupted jobs and missing files. A metadata-only run leaves previous download states intact.
* Use the same data directory for all searches (override with --data before the command). A file lock rejects concurrent writers. Request starts are spaced at least 3.1 seconds apart across runs sharing the database. Separate deployments need shared rate coordination. Back up SQLite with its online backup API and retain the PDFs and approval file.

Review [arXiv API terms](https://info.arxiv.org/help/api/tou.html), [bulk access guidance](https://info.arxiv.org/help/bulk_data.html) and [licenses](https://info.arxiv.org/help/license/index.html). Link readers to the source URL. This worker targets focused searches. Use the dedicated bulk services for corpus-scale harvesting.

Run offline checks with `python3 -m unittest -v`.
