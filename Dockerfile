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

# PuLID primero: su requirements.txt puede bajar torch/diffusers a versiones viejas.
# Lo instalamos acá para que nuestras versiones específicas queden encima después.
RUN git clone https://github.com/ToTheBeginning/PuLID.git /app/PuLID && \
    pip install --no-cache-dir -r /app/PuLID/requirements.txt || true

# torch 2.6 con CUDA 12.4 — sobreescribe lo que haya instalado PuLID
RUN pip install --no-cache-dir --upgrade --force-reinstall \
    --index-url https://download.pytorch.org/whl/cu124 \
    "torch==2.6.0+cu124" \
    "torchvision==0.21.0+cu124" \
    "torchaudio==2.6.0+cu124"

# Verificación: falla el build si torch quedó en versión vieja
RUN python -c "import torch; v=torch.__version__; assert v >= '2.6', f'torch {v} < 2.6 — upgrade falló'; print(f'OK build: torch {v}')"

# diffusers/transformers git — sobreescribe versión antigua del requirements.txt de PuLID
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

# Dependencias de InsightFace/PuLID que no vienen en requirements.txt
RUN pip install --no-cache-dir \
    "insightface>=0.7.3" \
    "onnxruntime-gpu>=1.16.0" \
    "opencv-python-headless" \
    "facexlib" \
    "ftfy"

ENV PYTHONPATH="/app:${PYTHONPATH}"

COPY handler.py skin_postprocess.py ./

CMD ["python", "-u", "handler.py"]
