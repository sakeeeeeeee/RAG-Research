"""CLI compatibility entrypoint for the safe full25 vectorstore builder."""

from src.embedding.full25_builder import (
    BATCH_SIZE,
    CHUNK_DIR,
    COLLECTIONS,
    PROJECT_ROOT,
    STRATEGIES,
    VECTORSTORE_ROOT,
    build_argument_parser,
    build_vectorstore,
    load_strategy_chunks,
    main,
    prepare_all_strategies,
    show_dry_run,
)


if __name__ == "__main__":
    raise SystemExit(main())
