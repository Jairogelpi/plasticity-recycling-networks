FROM python:3.11-slim

WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends git curl build-essential && rm -rf /var/lib/apt/lists/*

# Install Lean 4 (elan) for machine-checked theorem verification
RUN curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y --default-toolchain leanprover/lean4:v4.37.1
ENV PATH="/root/.elan/bin:${PATH}"

COPY . /workspace

# Install pinned Python verification + numerical dependencies
RUN pip install --no-cache-dir numpy sympy z3-solver pytest matplotlib torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir numpy sympy z3-solver pytest matplotlib

CMD ["python", "reproduce_all.py"]
