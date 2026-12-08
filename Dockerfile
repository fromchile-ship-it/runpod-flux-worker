FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

RUN pip install --no-cache-dir \
    diffusers>=0.30.0 \
    transformers>=4.44.0 \
    accelerate>=0.33.0 \
    safetensors \
    runpod \
    Pillow \
    sentencepiece

COPY handler.py .

CMD ["python", "-u", "handler.py"]
