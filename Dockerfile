# ─────────────────────────────────────────
#  MLOps Signal Pipeline — Dockerfile
#  Base: python:3.9-slim (as required)
# ─────────────────────────────────────────
FROM python:3.9-slim

# Set working directory inside container
WORKDIR /app

# Copy dependency list first (layer caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files into the container
COPY run.py       .
COPY config.yaml  .
COPY data.csv     .

# Run the pipeline — no hardcoded paths, all via CLI args
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
