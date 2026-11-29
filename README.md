# G175 / MP023 — Cab pick-up time prediction

This SCSE3040 MLOps project estimates cab pick-up times in Lucknow. It predicts `pickup_eta_min` from eight booking features. Mean absolute error (MAE) is the average absolute prediction error in minutes.

## Group G175

| Member | Enrollment | Work visible in the repository |
| --- | --- | --- |
| Aanya Srivastava | S24CSEU0952 | FastAPI, validation, logging, tests, and CI |
| Paridhi Singhal | S24CSEU1738 | Listed in the supplied roster |
| Neeraj | S24CSEU1722 | Data checks, cleaning, and DVC |
| Ayush Gupta | S24CSEU0913 | Training, model comparison, and the released v1 pipeline |
| Rudra Sahu | S24CSEU0933 | Monitoring, v2 retraining, MLflow comparison, and holdout predictions |

See the [supplied roster](GROUP.md), [assignment](PROBLEM.md), and [handbook](STUDENT_HANDBOOK.md).

## Original data and training

The holdout features are included in `data/raw/`. To rerun training, download `original-data.zip` from the [starter data release](https://github.com/rudra-sahu246/G175_MP023/releases/tag/starter-data-v1) and extract `train.csv` and `later.csv` into `data/raw/`. Their DVC pointers are checked in. Compare file checksums with [the recorded SHA-256 values](reports/original_data_sha256.json). The training file SHA-256 is `b054947a822e255fa0a005b84fd1a857566f2400bdb941a92567f862368b1fb6`.

The Day 1 cleaning rules remove exact duplicates, mark the documented sentinel and stuck rain readings missing, correct verified target typos, and exclude the post-event feature from model input. See the [cleaning summary](reports/cleaning_summary.json). [params.yaml](params.yaml) declares raw paths, the target, model inputs, and the tracking experiment.

For Day 4, use a dedicated Python environment with the following commands from the repository root. The service uses its own requirements because its FastAPI and pandas pins conflict with MLflow's bounds.

```powershell
python -m venv .venv-day4
.venv-day4/Scripts/python -m pip install -r requirements-day4.txt
.venv-day4/Scripts/python -m pip install -e . --no-deps
.venv-day4/Scripts/python -m mp023.predict_holdout
```

This uses the included Day 4 registry and serving export to write [predictions/holdout_predictions.csv](predictions/holdout_predictions.csv). The command verifies the champion version, run ID, artifact checksum, output columns, and the input ID sequence.

To reproduce Day 4 training, use a scratch copy without `mlflow.db`. Run `python -m mp023.retraining` in the Day 4 environment before running prediction. The script checks the raw file hashes and the [published v1 checksum](https://github.com/rudra-sahu246/G175_MP023/releases/tag/mp023-day2-champion-v1), reapplies the Day 1 rules in memory, fits v2, and writes a fresh registry and champion export. Train/monitoring results are in [reports/findings.yaml](reports/findings.yaml) and [reports/monitoring_report.json](reports/monitoring_report.json).

Day 2 published its [validation comparison](reports/model_comparison.csv) and released v1 artifact. The checked-in registry has five runs with MAE and the original training SHA-256. It records the released v1 as an import, preserves its original run ID, and includes fresh chronological evaluations of the median baseline and the 200-tree and 300-tree forests. The two registered versions reference checked-in joblib artifacts. The v2 comparison uses the last 30% of later records after a stable date sort.

Driver distance had the highest PSI at **5.7317**. This shift matters because the pipeline uses driver distance to estimate pickup time. Tech Park had the highest v1 MAE on the full later dataset at **13.97 minutes**. On the same 90 held-back later records, v1 scored **5.7292 minutes** and v2 scored **2.5578 minutes**. The **55.36%** reduction cleared the 10% promotion threshold, so v2 became champion and generated all 250 holdout predictions. The course P13 lab procedure was unavailable. The report records the quantile binning and smoothing used here.

## Serve and test

Use a separate environment with the Day 3 dependency versions.

```powershell
python -m venv .venv-service
.venv-service/Scripts/python -m pip install -r requirements.txt
.venv-service/Scripts/python -m pip install -e . --no-deps
.venv-service/Scripts/python -m pytest -q
.venv-service/Scripts/python -m uvicorn app.main:app --port 8000
```

`GET /health` returns `{"status":"ok"}`. Send this JSON body to `POST /predict`.

```json
{"drivers_nearby":8,"distance_to_driver_km":3.2,"hour":17,"rain_mm":0,"surge":1.4,"road_closures":0,"car_type":"sedan","zone":"Airport"}
```

The response has one numeric field, `prediction`, in minutes. Distance above 15 km and rainfall below 0 mm are rejected. Successful requests emit a JSON event.

The [Actions workflow](https://github.com/rudra-sahu246/G175_MP023/actions/workflows/ci.yml) runs on each push. It runs pytest with the committed champion, builds the image, and checks the container's health and prediction endpoints.

```powershell
docker build -t mp023-api:1.0 .
docker run --rm -p 8000:8000 mp023-api:1.0
```

For Kubernetes, make `mp023-api:1.0` available to the cluster, then run `kubectl apply -f k8s/`. The manifests define three replicas, readiness and liveness probes on `/health`, and the `mp023-svc` Service forwarding port 80 to port 8000.

Each official member submits the same final repository URL and their own contribution using the course submission form.
