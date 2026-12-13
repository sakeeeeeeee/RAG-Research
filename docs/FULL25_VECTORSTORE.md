# Full25 vectorstore pipeline

This project builds three separate Chroma indexes from the audited chunk JSON in
`data/chunks_full25_rebuilt_exact/`:

| Strategy | Expected documents | Expected chunks |
| --- | ---: | ---: |
| `fixed_size` | 25 | 297 |
| `recursive_character` | 25 | 327 |
| `semantic` | 25 | 382 |

The expected embedding model is `text-embedding-3-small` with 1,536 dimensions.
The default provider endpoint is `https://api.openai.com/v1`; compatible providers
can be selected with environment variables described in `.env.example`. API keys
belong only in the untracked `.env` file or the process environment.

## Preflight and build

From the repository root, activate the project environment and install runtime
dependencies with `pip install -r requirements.txt`. Evaluation-only dependencies
are listed separately in `requirements-evaluation.txt`.

Run a local preflight before any API use:

```powershell
python -m src.embedding.build_vectorstore
```

This reads the chunk inputs, checks their schema and IDs, computes fingerprints,
and reports chunk/token counts. It does not call an API. To build the three
indexes, `--execute` is required:

```powershell
python -m src.embedding.build_vectorstore --execute
```

Building submits chunk texts to the configured embedding API. Each strategy is
built and verified before the next starts. On an interrupted build, resume only
when the input files, provider endpoint, model, configuration, and saved batch
checkpoint are unchanged:

```powershell
python -m src.embedding.build_vectorstore --execute --resume
```

Do not use `--resume` to bypass a fingerprint or checkpoint mismatch. Preserve
the staging directory for diagnosis if validation fails.

## Storage and validation

The three local indexes are stored under `vectorstore/full25/<strategy>/`.
Build checkpoints and staging data are local artifacts and are excluded from
Git. Per-strategy manifests record the input hashes, chunk IDs, chunk counts,
chunking parameters, provider identity, endpoint, model, dimensions, and schema
version. The root manifest is `COMPLETE` only after all three strategy indexes
pass validation; the RAG pipeline rejects an incomplete root manifest.

Validation compares complete ID sets, not only counts, and checks document,
page, and source-offset metadata after Chroma round-trip. The `page_numbers`
list is serialized as JSON text in Chroma metadata and restored to integer lists
when read. Publication uses same-volume directory rename after closing the
Chroma client; an existing target is never replaced.

## Experiment runner

`src/generation/experiment_runner.py` explicitly selects the `full25` corpus and
uses all 25 documents for retrieval. Its nine scenarios are the three chunking
strategies crossed with Top-K values 3, 5, and 10. Running it performs query
embeddings and answer generation; evaluation may also call RAGAS. These are
separate API-using operations from vectorstore construction.
