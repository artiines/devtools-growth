FROM python:3.12-slim

# Install Rust toolchain for compiling the PyO3 extension
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Cargo.toml ./
COPY src ./src
RUN maturin build --release && pip install --no-cache-dir target/wheels/*.whl

COPY data_pipeline.py python_engine.py app.py ./

EXPOSE 8501
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
