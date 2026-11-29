import json
import platform
import shutil
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
import yaml
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from mp023.cleaning import clean_training_data
from mp023.config import load_config
from mp023.monitoring import psi, zone_errors
from mp023.predict_holdout import digest
from mp023.training import calculate_metrics, chronological_split, create_preprocessor


V1 = Path("models/v1.joblib")
V2 = Path("models/v2.joblib")
EXPORT = Path("models/model.joblib")
FINDINGS = Path("reports/findings.yaml")
METADATA = Path("models/champion_metadata.json")
HANDOFF = Path("reports/day2_champion_handoff.json")
REPORT = Path("reports/monitoring_report.json")
V1_HASH = "361b63375cb0a1d82f53d747443655d7bda0f177b4e8051f5513552ecb03ebad"
TRACKING_URI = "sqlite:///mlflow.db"
DAY3_HANDOFF_COMMIT = "acbf7b512f9272e599a68c62c401f8a78d2047c7"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def partition_details(rows):
    return {
        "rows": len(rows),
        "first_date": rows["date"].min().date().isoformat(),
        "last_date": rows["date"].max().date().isoformat(),
        "record_ids": rows["record_id"].tolist(),
    }


def register_candidate(client, experiment_id, name, version, path, params, metrics, tags):
    with mlflow.start_run(experiment_id=experiment_id, run_name=f"Day 4 v{version}") as run:
        mlflow.log_params({**params, "artifact_sha256": digest(path)})
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        model = client.create_model_version(name, path.as_posix(), run.info.run_id)
        if int(model.version) != version:
            raise RuntimeError(f"Expected v{version}, registry returned v{model.version}")
        return model.run_id


def record_validation_experiments(experiment_id, train, features, target, v1, data_sha256):
    fit_x, check_x, fit_y, check_y = chronological_split(train, train[features], train[target])
    candidates = {
        "Baseline_DummyRegressor": DummyRegressor(strategy="median"),
        "RandomForest_200_Trees": clone(v1.named_steps["model"]).set_params(n_estimators=200),
        "RandomForest_300_Trees": clone(v1.named_steps["model"]).set_params(n_estimators=300),
    }
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", create_preprocessor()), ("model", estimator)])
        pipeline.fit(fit_x, fit_y)
        metrics = calculate_metrics(check_y, pipeline.predict(check_x))
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"Day 2 rerun: {name}"):
            mlflow.log_params({
                **estimator.get_params(),
                "model_type": type(estimator).__name__,
                "data_sha256": data_sha256,
                "train_rows": len(fit_x),
                "validation_rows": len(check_x),
                "split_method": "chronological_80_20",
                "target": target,
            })
            mlflow.log_metrics(metrics)
            mlflow.set_tag("source", "Recomputed Day 2 validation")


def main():
    if Path("mlflow.db").exists():
        raise FileExistsError("Use a fresh checkout without mlflow.db to reproduce Day 4")

    config = load_config()
    data = config["data"]
    features = config["features"]
    target = config["target"]["column"]
    findings = yaml.safe_load(FINDINGS.read_text(encoding="utf-8"))
    handoff = read_json(HANDOFF)
    expected_hashes = read_json(Path("reports/original_data_sha256.json"))
    hashes = {
        Path(data[key]).name: digest(data[key])
        for key in ("train_path", "later_path", "holdout_path")
    }
    if hashes != expected_hashes or digest(V1) != V1_HASH:
        raise ValueError("Starter data or released v1 failed checksum verification")

    raw = pd.read_csv(data["train_path"], dtype={"record_id": "string"})
    train, cleaning_summary = clean_training_data(raw, findings["data_issues"])
    columns = ["record_id", "date", *features, target]
    train = train[columns]
    later = pd.read_csv(data["later_path"], dtype={"record_id": "string"})[columns]
    later["zone"] = later["zone"].str.strip()
    later["date"] = pd.to_datetime(later["date"], errors="raise")
    if (later["date"].isna().any() or later["record_id"].isna().any()
            or not later["record_id"].is_unique
            or set(later["record_id"]) & set(train["record_id"])):
        raise ValueError("Expected distinct later records with known dates")
    if set(later["zone"]) != set(findings["monitoring"]["mae_by_group"]):
        raise ValueError("Unexpected later zone labels")

    common_numeric = sorted(set(train.select_dtypes("number")) & set(later.select_dtypes("number")))
    drift = {column: psi(train[column], later[column]) for column in common_numeric}
    required_psi = {column: drift[column]["psi"] for column in findings["monitoring"]["psi"]}
    most_drifted = max(sorted(required_psi), key=required_psi.get)

    ordered = later.sort_values("date", kind="stable")
    split = 7 * len(ordered) // 10
    if not 0 < split < len(ordered):
        raise ValueError("Later data must supply both fitting and check rows")
    later_train, check = ordered.iloc[:split], ordered.iloc[split:]
    combined = pd.concat([train, later_train], ignore_index=True)
    v1 = joblib.load(V1)
    v2 = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", clone(v1.named_steps["model"])),
    ])
    v2.fit(combined[features], combined[target])
    mae_v1 = float(mean_absolute_error(check[target], v1.predict(check[features])))
    mae_v2 = float(mean_absolute_error(check[target], v2.predict(check[features])))
    groups = zone_errors(later, target, v1.predict(later[features]))
    worst_zone = max(sorted(groups), key=lambda zone: groups[zone]["mae"])
    promote = mae_v1 > 0 and mae_v2 <= 0.90 * mae_v1
    decision = "promote" if promote else "keep"
    version = 2 if promote else 1
    improvement = 100 * (mae_v1 - mae_v2) / mae_v1 if mae_v1 > 0 else None

    joblib.dump(v2, V2, compress=3)
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    experiment = mlflow.set_experiment(config["tracking"]["experiment_name"])
    name = handoff["registered_model"]
    train_hash = hashes[Path(data["train_path"]).name]
    record_validation_experiments(experiment.experiment_id, train, features, target, v1, train_hash)
    client.create_registered_model(name)
    v1_run = register_candidate(
        client, experiment.experiment_id, name, 1, V1,
        {**handoff["parameters"], "data_sha256": train_hash},
        {"mae": handoff["validation_metrics"]["mae"], "mae_on_later_check": mae_v1},
        {"source": "imported Day 2 release", "original_day2_run_id": handoff["run_id"]},
    )
    v2_run = register_candidate(
        client, experiment.experiment_id, name, 2, V2,
        {
            **handoff["parameters"],
            "data_sha256": train_hash,
            "later_sha256": hashes[Path(data["later_path"]).name],
            "cleaned_train_rows": len(train),
            "later_train_rows": len(later_train),
            "fit_rows": len(combined),
            "check_rows": len(check),
        },
        {"mae": mae_v2, "mae_v1_on_later_check": mae_v1},
        {"owner": "Rudra", "split": "first 70% by date, stable input order on ties"},
    )
    client.set_registered_model_alias(name, "champion", str(version))
    selected = client.get_model_version_by_alias(name, "champion")
    shutil.copyfile(selected.source, EXPORT)
    write_json(METADATA, {
        **handoff,
        "model_version": version,
        "run_id": selected.run_id,
        "experiment": "Day 4 v2" if promote else handoff["experiment"],
        "validation_metrics": {"mae_on_later_check": mae_v2} if promote else handoff["validation_metrics"],
        "original_day2_run_id": handoff["run_id"],
        "artifact_sha256": digest(EXPORT),
    })
    findings["tracking"].update(
        experiment_name=experiment.name,
        best_run_id=v1_run,
        registered_model_name=name,
        champion_version=version,
    )
    findings["monitoring"].update(
        psi=required_psi,
        most_drifted_feature=most_drifted,
        mae_by_group={zone: values["mae"] for zone, values in groups.items()},
        worst_served_group=worst_zone,
        mae_v1_on_check=mae_v1,
        mae_v2_on_check=mae_v2,
        decision=decision,
    )
    FINDINGS.write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")
    write_json(REPORT, {
        "starting_commit": DAY3_HANDOFF_COMMIT,
        "runtime": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__, "mlflow": mlflow.__version__,
        },
        "data_sha256": hashes,
        "cleaning_summary": cleaning_summary,
        "cleaned_training_rows": len(train),
        "later_rows": len(later),
        "drift": {
            "method": "10 reference quantile bins, duplicate edges collapsed, zeros replaced by 1e-6",
            "edge_convention": "First and last null edges stand for negative and positive infinity",
            "tie_break": "First name in alphabetical order",
            "required_features": {column: drift[column] for column in required_psi},
            "other_comparable_numeric_columns": {
                column: drift[column] for column in drift.keys() - required_psi.keys()
            },
            "most_drifted_required_feature": most_drifted,
            "most_drifted_numeric_column": max(sorted(drift), key=lambda column: drift[column]["psi"]),
        },
        "v1_errors_by_zone": groups,
        "worst_v1_zone": worst_zone,
        "later_fit": partition_details(later_train),
        "later_check": partition_details(check),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "relative_improvement_percent": improvement,
        "decision": decision,
        "champion_version": version,
        "v1_imported_run_id": v1_run,
        "original_day2_run_id": handoff["run_id"],
        "v2_run_id": v2_run,
    })
    print(f"v1 MAE {mae_v1:.4f}, v2 MAE {mae_v2:.4f}, decision {decision}, champion v{version}")


if __name__ == "__main__":
    main()
