import sys
import traceback

print(f"Python: {sys.version}")

try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"ERROR cargando torch: {e}")
    sys.exit(1)

try:
    import torchvision
    print(f"torchvision: {torchvision.__version__}")
except Exception as e:
    print(f"torchvision no disponible: {e}")

try:
    import diffusers
    print(f"diffusers: {diffusers.__version__}")
    _chroma_attrs = [x for x in dir(diffusers) if 'chroma' in x.lower() or 'Chroma' in x]
    print(f"Clases Chroma en diffusers: {_chroma_attrs}")
except Exception as e:
    print(f"ERROR cargando diffusers: {e}")
    traceback.print_exc()
    sys.exit(1)

try:
    from diffusers import ChromaPipeline
    print("ChromaPipeline importado OK")
except Exception as e:
    print(f"ERROR importando ChromaPipeline: {type(e).__name__}: {e}")
    traceback.print_exc()
    sys.exit(1)

import runpod
import torch
import base64
from io import BytesIO
import os

MODEL_PATH = os.environ.get("MODEL_PATH", "/runpod-volume/models/chroma/Chroma1-HD")
LORA_PATH = os.environ.get("LORA_PATH", "/runpod-volume/loras/liora_sol_lora_v1.safetensors")

pipe = None

def load_model():
    global pipe
    print(f"Cargando modelo desde {MODEL_PATH}...")

    try:
        pipe = ChromaPipeline.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        print("Pipeline en memoria OK.")
    except Exception as e:
        print(f"ERROR en from_pretrained: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)

    if os.path.exists(LORA_PATH):
        print(f"Cargando LoRA desde {LORA_PATH}...")
        try:
            pipe.load_lora_weights(LORA_PATH)
            print("LoRA OK.")
        except Exception as e:
            print(f"ERROR LoRA: {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.exit(1)

    print("Activando sequential CPU offload...")
    try:
        pipe.enable_sequential_cpu_offload()
        print("Sequential CPU offload activado.")
    except Exception as e:
        print(f"ERROR cpu_offload: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)

    print("Modelo listo!")

def handler(job):
    job_input = job["input"]
    seed = job_input.get("seed", None)
    generator = torch.Generator("cuda").manual_seed(seed) if seed else None

    output = pipe(
        prompt=job_input.get("prompt", ""),
        width=job_input.get("width", 1024),
        height=job_input.get("height", 1024),
        num_inference_steps=job_input.get("num_inference_steps", 8),
        guidance_scale=0,
        joint_attention_kwargs={"scale": job_input.get("lora_scale", 0.9)},
        generator=generator,
    )
    buffered = BytesIO()
    output.images[0].save(buffered, format="PNG")
    return {"image": base64.b64encode(buffered.getvalue()).decode("utf-8")}

if __name__ == "__main__":
    load_model()
    runpod.serverless.start({"handler": handler})
