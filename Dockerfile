# Python 3.12 with a Java runtime for Spark and a compiler for PyFIM
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        openjdk-17-jre-headless build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY nextcourse ./nextcourse
RUN pip install --no-cache-dir -r requirements.txt jupyterlab pytest \
    && pip install --no-cache-dir -e . --no-deps

COPY . .

# Mount the Kaggle files at /app/data, or generate synthetic ones with
#   docker run --rm -v "$PWD/data:/app/data" IMAGE nextcourse-synth data
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root"]
