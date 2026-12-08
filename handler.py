import runpod
import torch
from diffusers import FluxPipeline
import base64
from io import BytesIO
import os

MODEL_PATH = os.environ.get("MODEL_PATH", "/runpod-volume/models/chroma/Chroma1-HD")
LORA_PATH = os.environ.get("LORA_PATH", "/runpod-volume/loras/liora_sol_lora_v1.safetensors")

pipe = None

def load_model():
    global pipe
    # Debug: listar estructura del volumen
    import glob
    print("=== ESTRUCTURA /runpod-volume/ ===")
    for item in sorted(glob.glob("/runpod-volume/**", recursive=True))[:60]:
        print(item)
    print("=== FIN ESTRUCTURA ===")
    print(f"Cargando modelo desde {MODEL_PATH}...")
    pipe = FluxPipeline.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        local_files_only=True
    )
    if os.path.exists(LORA_PATH):
        print(f"Cargando LoRA desde {LORA_PATH}...")
        pipe.load_lora_weights(LORA_PATH)
    pipe.enable_model_cpu_offload()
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
