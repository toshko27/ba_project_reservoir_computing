"""Read completed trials from single-objective Optuna databases in read-only mode."""

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path


def completed_trials(
    path: Path, study_name: str, *, decode_params: bool = False
) -> Iterator[tuple[int, float, dict[str, float], dict[str, object]]]:
    """Yield trial number, objective, numeric parameters and decoded attributes."""
    if decode_params:
        # Optuna stores all parameters as floats. Restore the original types
        # for CSVs whose integer fields are parsed with int(text).
        from optuna.distributions import json_to_distribution

    if not path.is_file():
        raise FileNotFoundError(path)

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        study = db.execute(
            "SELECT study_id FROM studies WHERE study_name = ?", (study_name,)
        ).fetchone()
        if study is None:
            raise ValueError(f"{path} does not contain study {study_name!r}")

        directions = db.execute(
            "SELECT objective, direction FROM study_directions WHERE study_id = ?",
            study,
        ).fetchall()
        if directions != [(0, "MAXIMIZE")]:
            raise ValueError(
                f"{path}: expected one maximization objective for {study_name!r}"
            )

        # Keep trials with missing or extra objectives visible for validation.
        trials = db.execute(
            """
            SELECT t.trial_id, t.number, v.objective, v.value, v.value_type,
                   COUNT(v.trial_id)
            FROM trials AS t LEFT JOIN trial_values AS v ON v.trial_id = t.trial_id
            WHERE t.study_id = ? AND t.state = 'COMPLETE'
            GROUP BY t.trial_id
            ORDER BY t.number
            """,
            study,
        )
        parameter_query = (
            "SELECT param_name, param_value, distribution_json FROM trial_params WHERE trial_id = ?"
            if decode_params
            else "SELECT param_name, param_value, NULL FROM trial_params WHERE trial_id = ?"
        )
        for trial_id, number, objective, value, value_type, count in trials:
            if not isinstance(number, int):
                raise ValueError(
                    f"{path}: trial ID {trial_id} has an invalid trial number"
                )
            if count != 1 or objective != 0:
                raise ValueError(
                    f"{path}: trial {number} must have exactly one objective (0)"
                )
            if (
                value_type != "FINITE"
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"{path}: trial {number} has a missing or non-finite objective"
                )

            params = {}
            for name, raw_value, distribution in db.execute(
                parameter_query,
                (trial_id,),
            ):
                if decode_params:
                    raw_value = json_to_distribution(distribution).to_external_repr(
                        raw_value
                    )
                params[name] = raw_value
            attrs = {
                name: json.loads(raw)
                for name, raw in db.execute(
                    "SELECT key, value_json FROM trial_user_attributes WHERE trial_id = ?",
                    (trial_id,),
                )
            }
            yield number, float(value), params, attrs
