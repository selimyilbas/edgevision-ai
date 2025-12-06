# Production-Grade FastAPI + TensorRT Dockerfile
# NOT: Bu base image Linux + NVIDIA GPU içindir. M2 Mac'te çalışmayacak, ama production sunucu için doğrudur.

FROM nvcr.io/nvidia/tensorrt:23.10-py3

# Çalışma dizini
WORKDIR /app

# Sistemde bazı temel paketler
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev python3-pip python3-venv \
    libglib2.0-0 libsm6 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Host'taki requirements.txt dosyasını kopyala ve bağımlılıkları kur
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Tüm projeyi container içine kopyala
COPY . /app

# Çevre değişkenleri
ENV TRT_ENGINE=models/model_fp16.engine
ENV ONNX_MODEL=models/best.onnx
ENV PYTHONUNBUFFERED=1

# TensorRT runtime'ın NVIDIA GPU'yu kullanabilmesi için gerekli (deploy ortamında)
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# API portu
EXPOSE 8000

# Health check (deployment ortamı için, isteğe bağlı)
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# FastAPI server'ı başlat
CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
