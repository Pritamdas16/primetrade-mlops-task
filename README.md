# MLOps Signal Pipeline — Task 0

A minimal MLOps-style batch job that loads OHLCV data, computes a rolling mean on `close`, generates a binary trading signal, and writes structured metrics + logs.

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Configuration (seed, window, version)
├── data.csv         # OHLCV dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Docker build spec
├── metrics.json     # Sample output from successful run
├── run.log          # Sample log from successful run
└── README.md        # This file
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the pipeline
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

After running, check:
- `metrics.json` — structured output metrics
- `run.log` — detailed execution log

---

## Docker Build & Run

### Build the image
```bash
docker build -t mlops-task .
```

### Run the container
```bash
docker run --rm mlops-task
```

The container will:
1. Run the full pipeline inside Docker
2. Print the final metrics JSON to stdout
3. Exit with code `0` on success, non-zero on failure

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | Random seed for reproducibility      |
| `window`  | int    | Rolling mean window size             |
| `version` | string | Pipeline version tag                 |

---

## Signal Logic

- **Rolling mean**: computed on `close` with `window=5`, `min_periods=window`
- First `window-1` rows produce NaN rolling mean → excluded from signal computation
- `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` over valid (non-NaN) rows only

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4953,
  "latency_ms": 18,
  "seed": 42,
  "status": "success"
}
```

### Error output (if pipeline fails)
```json
{
  "version": "v1",
  "status": "error",
  "error_message": "FileNotFoundError: Input file not found: data.csv"
}
```

---

## Reproducibility

- `numpy.random.seed(seed)` is set before any processing
- Same `config.yaml` → identical `metrics.json` on every run
- Docker image pins exact library versions via `requirements.txt`
