# =============================================================================
# Modern NIDS 2.0 多阶段容器构建文件 (C++20 Core + Python PyTorch/ONNX Engine)
# =============================================================================

FROM ubuntu:24.04 AS cpp-builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build libomp-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt CMakePresets.json ./
COPY cpp ./cpp
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DNIDS_BUILD_TESTS=ON \
    && cmake --build build --parallel \
    && ctest --test-dir build --output-on-failure

FROM python:3.12-slim AS runtime
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cpp-builder /src/build/cpp/nids-core /usr/local/bin/nids-core
COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY zeek ./zeek

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .

EXPOSE 8088
CMD ["nids", "serve", "--host", "0.0.0.0", "--port", "8088"]
