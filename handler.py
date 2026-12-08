import sys
import traceback

print(f"Python: {sys.version}")

try:
    import diffusers
    print(f"diffusers: {diffusers.__version__}")
except Exception as e:
    print(f"ERROR cargando diffusers: {e}")
    traceback.print_exc()
    sys.exit(1)

# Registrar ChromaTransformer2DModel en el namespace de diffusers si no está disponible
_chroma_attrs = [x for x in dir(diffusers) if 'chroma' in x.lower() or 'Chroma' in x]
print(f"Clases Chroma en diffusers: {_chroma_attrs}")

if not hasattr(diffusers, 'ChromaTransformer2DModel'):
    print("ChromaTransformer2DModel ausente — intentando registrar desde módulos internos...")
    import importlib
    _registered = False
    for _mod_path in [
        'diffusers.models.transformers.transformer_flux',
        'diffusers.models.transformers.transformer_chroma',
        'diffusers.models.transformers',
        'diffusers.models',
    ]:
        try:
            _mod = importlib.import_module(_mod_path)
            if hasattr(_mod, 'ChromaTransformer2DModel'):
                diffusers.ChromaTransformer2DModel = getattr(_mod, 'ChromaTransformer2DModel')
                print(f"  OK: ChromaTransformer2DModel registrado desde {_mod_path}")
                _registered = True
                break
            else:
                _chroma_in_mod = [x for x in dir(_mod) if 'chroma' in x.lower() or 'Chroma' in x]
                print(f"  {_mod_path}: no tiene la clase (Chroma en mod: {_chroma_in_mod})")
        except Exception as _e:
            print(f"  {_mod_path}: error al importar: {_e}")
    if not _registered:
        print("  FALLO: ChromaTransformer2DModel no encontrado en diffusers internals")
        sys.exit(1)
else:
    print("ChromaTransformer2DModel ya disponible en diffusers OK")

try:
    from diffusers import FluxPipeline
    print("FluxPipeline importado OK")
except Exception as e:
    print(f"ERROR importando FluxPipeline: {type(e).__name__}: {e}")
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
        pipe = FluxPipeline.from_pretrained(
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
