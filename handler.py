import sys
import traceback
import time
import os

print(f"Python: {sys.version}")

try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"ERROR cargando torch: {e}")
    sys.exit(1)

try:
    import diffusers
    print(f"diffusers: {diffusers.__version__}")
except Exception as e:
    print(f"ERROR cargando diffusers: {e}")
    traceback.print_exc()
    sys.exit(1)

try:
    from diffusers import FluxPipeline
    print("FluxPipeline importado OK")
except Exception as e:
    print(f"ERROR importando FluxPipeline: {type(e).__name__}: {e}")
    traceback.print_exc()
    sys.exit(1)

import runpod
import base64
from io import BytesIO

MODEL_ID = "black-forest-labs/FLUX.1-dev"
MODEL_PATH = "/runpod-volume/models/flux/FLUX.1-dev"
LORA_PATH = os.environ.get("LORA_PATH", "/runpod-volume/loras/liora_sol_lora_v1.safetensors")
HF_TOKEN = os.environ.get("HF_TOKEN", None)

if HF_TOKEN:
    try:
        from huggingface_hub import login
        login(token=HF_TOKEN)
        print(f"HuggingFace login OK (token length: {len(HF_TOKEN)})")
    except Exception as e:
        print(f"WARN HuggingFace login: {type(e).__name__}: {e}")
else:
    print("WARN: HF_TOKEN no está configurado — repos privados/gated fallarán")

pipe = None

def load_model():
    global pipe

    if os.path.exists(MODEL_PATH) and os.listdir(MODEL_PATH):
        print(f"Modelo encontrado en volumen: {MODEL_PATH}")
        source = MODEL_PATH
        local_only = True
    else:
        print(f"Modelo no está en volumen. Descargando {MODEL_ID} desde HuggingFace (~24GB)...")
        os.makedirs(MODEL_PATH, exist_ok=True)
        source = MODEL_ID
        local_only = False

    try:
        pipe = FluxPipeline.from_pretrained(
            source,
            torch_dtype=torch.bfloat16,
            local_files_only=local_only,
        )
        print("Pipeline en memoria OK.")
    except Exception as e:
        print(f"ERROR en from_pretrained: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)

    if not local_only:
        print(f"Guardando modelo en volumen para próximas cargas...")
        try:
            pipe.save_pretrained(MODEL_PATH)
            print("Modelo guardado en volumen OK.")
        except Exception as e:
            print(f"WARN al guardar modelo: {type(e).__name__}: {e}")

    pipe.safety_checker = None

    if os.path.exists(LORA_PATH):
        print(f"Cargando LoRA desde {LORA_PATH}...")
        try:
            pipe.load_lora_weights(LORA_PATH)
            print("LoRA OK.")
        except Exception as e:
            print(f"ERROR LoRA: {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.exit(1)
    else:
        print(f"WARN: LoRA no encontrado en {LORA_PATH}")

    print("Activando CPU offloading...")
    try:
        pipe.enable_model_cpu_offload()
        print("CPU offloading activado OK.")
    except Exception as e:
        print(f"ERROR enable_model_cpu_offload: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)

    try:
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
        print("VAE tiling + slicing activados OK.")
    except Exception as e:
        print(f"WARN VAE tiling/slicing: {type(e).__name__}: {e}")

    print("Modelo listo!")

def handler(job):
    try:
        job_input = job["input"]

        if job_input.get("action") == "list_volume":
            import subprocess
            result = subprocess.run(
                ["find", "/runpod-volume", "-maxdepth", "4", "-type", "d"],
                capture_output=True, text=True, timeout=30
            )
            sizes = subprocess.run(
                ["du", "-sh", "--max-depth=3", "/runpod-volume"],
                capture_output=True, text=True, timeout=30
            )
            return {"dirs": result.stdout, "sizes": sizes.stdout}

        seed = job_input.get("seed", None)
        generator = torch.Generator("cuda").manual_seed(seed) if seed else None

        prompt = job_input.get("prompt", "")
        width = job_input.get("width", 1024)
        height = job_input.get("height", 1024)
        steps = job_input.get("num_inference_steps", 28)
        guidance = job_input.get("guidance_scale", 3.5)
        lora_scale = job_input.get("lora_scale", 0.9)

        print(f"Generando: '{prompt}' | {width}x{height} | steps={steps} | guidance={guidance} | lora_scale={lora_scale}")
        t0 = time.time()

        output = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            joint_attention_kwargs={"scale": lora_scale},
            generator=generator,
        )

        t1 = time.time()
        print(f"Inferencia completada en {t1 - t0:.1f}s")

        buffered = BytesIO()
        output.images[0].save(buffered, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        print(f"Imagen codificada: {len(img_b64) // 1024} KB (base64)")
        return {"image": img_b64}

    except Exception as e:
        print(f"ERROR en handler: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise

if __name__ == "__main__":
    load_model()
    runpod.serverless.start({"handler": handler})
