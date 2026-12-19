"""SQLite study management for the classification experiments."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def count_completed_trials(
    db_path: Path, study_name: str, paradigm: str, size: int | None
) -> int:
    """Count complete trials in one study, filtering shared quantum databases by size."""
    if not db_path.exists():
        return 0
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        study = db.execute(
            "SELECT study_id FROM studies WHERE study_name = ?", (study_name,)
        ).fetchone()
        if study is None:
            raise ValueError(f"{db_path} does not contain study {study_name!r}")
        if paradigm != "quantum":
            return db.execute(
                "SELECT COUNT(*) FROM trials WHERE study_id = ? AND state = 'COMPLETE'",
                study,
            ).fetchone()[0]

        rows = db.execute(
            "SELECT a.value_json FROM trials t "
            "LEFT JOIN trial_user_attributes a "
            "ON t.trial_id = a.trial_id AND a.key = 'n_qubits' "
            "WHERE t.study_id = ? AND t.state = 'COMPLETE'",
            study,
        ).fetchall()

    if any(value is None for (value,) in rows):
        raise ValueError(f"Completed quantum trials lack n_qubits in {db_path}")
    return sum(int(json.loads(value)) == size for (value,) in rows)


def study_db_filename(study_name: str, readout: str, nodes: int | None = None) -> str:
    """Only classical studies have a separate database for each reservoir size."""
    suffix = f"_nodes_{nodes}" if nodes is not None else ""
    return f"{study_name}_{readout}{suffix}.sqlite3"


def add_storage_arguments(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume-existing-db",
        action="store_true",
        help="Resume and append trials if the sqlite database already exists.",
    )
    mode.add_argument(
        "--overwrite-existing-db",
        action="store_true",
        help="Delete an existing sqlite database before starting the study.",
    )


def db_path_from_storage(storage: str, *, overwrite: bool = False) -> Path:
    from sqlalchemy.engine import make_url

    # Parse the same path Optuna opens, including relative sqlite:///file.db URLs.
    if not storage.startswith("sqlite:///"):
        raise ValueError(
            f"Only sqlite storage URLs are supported by this script, got: {storage}"
        )
    url = make_url(storage)
    if overwrite and (url.database == ":memory:" or "uri" in url.query):
        raise ValueError("Overwriting requires a plain SQLite file path.")
    if not url.database:
        raise ValueError("A SQLite database path is required.")
    return Path(url.database)


def remove_existing_sqlite_files(db_path: Path):
    for suffix in ("", "-shm", "-wal", "-journal"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)


def prepare_sqlite_storage(args, db_filename=None, base_config=None):
    """Validate the selected database before creating or replacing study files."""
    study_dir = args.output_root.resolve() / args.study_name
    if args.storage is None:
        if db_filename is None:
            db_filename = study_db_filename(
                args.study_name, args.readout, getattr(args, "nodes", None)
            )
        db_path = study_dir / db_filename
        storage = f"sqlite:///{db_path.resolve().as_posix()}"
    else:
        storage = args.storage
        db_path = db_path_from_storage(storage, overwrite=args.overwrite_existing_db)

    # A rejected invocation must leave the existing study and its metadata intact.
    if db_path.exists() and not (args.overwrite_existing_db or args.resume_existing_db):
        raise FileExistsError(
            "Database already exists. Use --resume-existing-db to append to it "
            "or --overwrite-existing-db to delete it and start fresh: "
            f"{db_path}"
        )

    study_dir.mkdir(parents=True, exist_ok=True)
    base_config_path = None
    if base_config is not None:
        base_config_path = study_dir / "base_config.json"
        base_config_path.write_text(json.dumps(base_config, indent=4))

    if args.overwrite_existing_db and db_path.exists():
        remove_existing_sqlite_files(db_path)

    return study_dir, base_config_path, storage, db_path


def create_seeded_study(args, storage):
    """Create or resume a single-objective study with the worker's TPE seed."""
    import optuna

    return optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        directions=["maximize"],
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        load_if_exists=args.resume_existing_db,
    )


def resume_command(script, readout, n_trials, size_flag, size, *, extra_args=()):
    """Build the worker invocation for a batch of outstanding trials."""
    command = [
        sys.executable,
        str(script),
        "--readout",
        readout,
        "--n-trials",
        str(n_trials),
        *extra_args,
        "--resume-existing-db",
    ]
    if size_flag is not None:
        command.extend((size_flag, str(size)))
    return command
