FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

RUN pip install --no-cache-dir --upgrade \
    "diffusers==0.31.0" \
    "transformers==4.46.3" \
    "accelerate==1.1.1" \
    "safetensors>=0.4.5" \
    "tokenizers>=0.20.3" \
    "runpod>=1.7.0" \
    "Pillow>=10.0.0" \
    "sentencepiece>=0.2.0"

COPY handler.py .

CMD ["python", "-u", "handler.py"]
