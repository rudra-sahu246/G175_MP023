import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from mp023.config import load_config


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    config = load_config()
    metadata = json.loads(Path("models/champion_metadata.json").read_text(encoding="utf-8"))
    findings = yaml.safe_load(Path("reports/findings.yaml").read_text(encoding="utf-8"))
    registry = MlflowClient(tracking_uri="sqlite:///mlflow.db")
    champion = registry.get_model_version_by_alias(metadata["registered_model"], "champion")
    model_path = Path("models/model.joblib")
    if (int(champion.version) != metadata["model_version"]
            or int(champion.version) != findings["tracking"]["champion_version"]
            or champion.run_id != metadata["run_id"]
            or digest(model_path) != metadata["artifact_sha256"]
            or digest(champion.source) != metadata["artifact_sha256"]):
        raise ValueError("Serving export, findings and MLflow champion disagree")

    source = pd.read_csv(
        config["data"]["holdout_path"],
        dtype={"record_id": "string"},
        keep_default_na=False,
    )
    features = config["features"]
    missing = set(["record_id", *features]) - set(source.columns)
    if missing:
        raise ValueError(f"Missing holdout columns: {sorted(missing)}")
    ids = source["record_id"]
    if ids.empty or ids.str.strip().eq("").any() or not ids.is_unique:
        raise ValueError("Expected nonempty and unique holdout IDs")

    frame = source[features].replace("", np.nan)
    for column in frame.columns.difference(["zone", "car_type"]):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    model = joblib.load(model_path)
    # A fixed tree accumulation order makes the exported results repeatable.
    model.set_params(model__n_jobs=1)
    predictions = model.predict(frame)
    if not np.isfinite(predictions).all():
        raise ValueError("Holdout predictions must be finite")
    output = Path("predictions/holdout_predictions.csv")
    output.parent.mkdir(exist_ok=True)
    pd.DataFrame({"record_id": ids, "prediction": predictions}).to_csv(
        output, index=False, lineterminator="\n"
    )
    saved = pd.read_csv(output, dtype={"record_id": "string"}, keep_default_na=False)
    if (list(saved) != ["record_id", "prediction"]
            or not saved["record_id"].equals(ids)
            or not np.isfinite(saved["prediction"]).all()):
        raise ValueError("Invalid holdout CSV after serialization")
    print(f"Saved {len(saved)} predictions using champion v{champion.version}: {output}")


if __name__ == "__main__":
    main()
