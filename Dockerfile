FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# ChromaPipeline exige torch>=2.6; --force-reinstall garantiza reemplazar el
# torch 2.4.0 de la imagen base. Versiones exactas con sufijo +cu124.
RUN pip install --no-cache-dir --upgrade --force-reinstall \
    --index-url https://download.pytorch.org/whl/cu124 \
    "torch==2.6.0+cu124" \
    "torchvision==0.21.0+cu124" \
    "torchaudio==2.6.0+cu124"

# Verificación: falla el build si torch quedó en versión vieja
RUN python -c "import torch; v=torch.__version__; assert v >= '2.6', f'torch {v} < 2.6 — upgrade falló'; print(f'OK build: torch {v}')"

RUN pip install --no-cache-dir \
    git+https://github.com/huggingface/diffusers.git \
    git+https://github.com/huggingface/transformers.git \
    "accelerate>=1.2.0" \
    "safetensors>=0.4.0" \
    "tokenizers>=0.20.0" \
    "runpod>=1.7.0" \
    "Pillow>=10.0.0" \
    "sentencepiece==0.2.0" \
    "protobuf>=3.20.0" \
    "peft>=0.12.0"

# PuLID — consistencia facial para FLUX
RUN pip install --no-cache-dir \
    "insightface>=0.7.3" \
    "onnxruntime-gpu>=1.16.0" \
    "opencv-python-headless" \
    "facexlib" \
    "ftfy"

RUN git clone https://github.com/ToTheBeginning/PuLID.git /app/PuLID && \
    pip install --no-cache-dir -r /app/PuLID/requirements.txt || true

ENV PYTHONPATH="/app:${PYTHONPATH}"

COPY handler.py .

CMD ["python", "-u", "handler.py"]
