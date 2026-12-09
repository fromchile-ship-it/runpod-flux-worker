FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# ChromaPipeline exige torch>=2.6; instalar desde CUDA 12.4 wheel index
# (también resuelve torchvision CUDA: 0.21.0 incluye el operador nms CUDA)
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu124 \
    "torch>=2.6.0" \
    "torchvision>=0.21.0" \
    "torchaudio>=2.6.0"

RUN pip install --no-cache-dir \
    git+https://github.com/huggingface/diffusers.git \
    git+https://github.com/huggingface/transformers.git \
    "accelerate>=1.2.0" \
    "safetensors>=0.4.0" \
    "tokenizers>=0.20.0" \
    "runpod>=1.7.0" \
    "Pillow>=10.0.0" \
    "sentencepiece==0.2.0" \
    "protobuf>=3.20.0"

COPY handler.py .

CMD ["python", "-u", "handler.py"]
