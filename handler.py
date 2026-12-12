import sys
import traceback
import time
import os
import json
import shutil
import base64
from io import BytesIO

# Redirigir cachés al volumen ANTES de cualquier import de HF/InsightFace
os.environ["HF_HOME"] = "/runpod-volume/cache"
os.environ["INSIGHTFACE_HOME"] = "/runpod-volume/models/insightface"
os.makedirs("/runpod-volume/cache", exist_ok=True)
os.makedirs("/runpod-volume/models/insightface", exist_ok=True)
os.makedirs("/runpod-volume/models/pulid", exist_ok=True)

print(f"Python: {sys.version}")
print(f"HF_HOME: {os.environ.get('HF_HOME')}")
print(f"INSIGHTFACE_HOME: {os.environ.get('INSIGHTFACE_HOME')}")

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
    from diffusers import FluxPipeline
    print("FluxPipeline importado OK")
except Exception as e:
    print(f"ERROR importando FluxPipeline: {type(e).__name__}: {e}")
    traceback.print_exc()
    sys.exit(1)

import runpod
import numpy as np
from PIL import Image

MODEL_ID = "black-forest-labs/FLUX.1-dev"
LORA_PATH = os.environ.get("LORA_PATH", "/runpod-volume/loras/liora_sol_lora_v1.safetensors")
HF_TOKEN = os.environ.get("HF_TOKEN", None)
PULID_PATH = os.environ.get("PULID_PATH", "/runpod-volume/models/pulid/pulid_flux_v0.9.1.safetensors")
REFERENCE_FACE_PATH = "/runpod-volume/loras/liora_sol_reference.jpg"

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
pulid_pipe = None


def load_model():
    global pipe

    cache_dir = os.environ.get("HF_HOME", "/runpod-volume/cache")
    model_cache = os.path.join(cache_dir, "hub", "models--black-forest-labs--FLUX.1-dev")
    if os.path.exists(model_cache):
        print(f"Modelo encontrado en caché del volumen: {model_cache}")
    else:
        print(f"Descargando {MODEL_ID} desde HuggingFace (~34GB) → {cache_dir} ...")

    for attempt in range(2):
        try:
            pipe = FluxPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.bfloat16,
            )
            print("Pipeline FLUX en memoria OK.")
            break
        except json.JSONDecodeError as e:
            if attempt == 0:
                print(f"WARN: Caché corrupta (JSONDecodeError: {e}) — eliminando y reintentando")
                shutil.rmtree(model_cache, ignore_errors=True)
                continue
            print(f"ERROR: from_pretrained falló tras 2 intentos: JSONDecodeError: {e}")
            traceback.print_exc()
            sys.exit(1)
        except Exception as e:
            print(f"ERROR en from_pretrained: {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.exit(1)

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

    # PuLID debe cargarse ANTES del CPU offloading
    load_pulid()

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


EVA_CLIP_MIN_BYTES = 100_000_000  # bajo esto el .pt está vacío o truncado (el válido pesa ~856MB)
PULID_EXPECTED_INJECTIONS = 20  # 10 bloques dobles (19, cada 2) + 10 simples (38, cada 4)
pulid_state = {"id": None, "weight": 1.0, "idx": 0}


def install_pulid_hooks(transformer, double_interval=2, single_interval=4):
    """Replica en diffusers el forward de PuLID-FLUX (flux/model.py).

    PuLIDPipeline solo cuelga pulid_ca en el transformer; quien lo usa es el forward
    propio de FLUX de PuLID. El FluxTransformer2DModel de diffusers no lo conoce y
    descarta 'id_embedding' en joint_attention_kwargs, así que se inyecta con hooks:
    tras cada bloque doble i % 2 == 0 y cada bloque simple i % 4 == 0 se suma
    id_weight * pulid_ca[k](id, hidden_states) (hidden_states = solo tokens de imagen).
    """
    def reset_hook(module, args):
        pulid_state["idx"] = 0

    def make_hook(i, interval):
        def hook(module, args, kwargs, output):
            if pulid_state["id"] is None or i % interval != 0:
                return output
            enc, hid = output
            ca = transformer.pulid_ca[pulid_state["idx"]]
            pulid_state["idx"] += 1
            hid = hid + pulid_state["weight"] * ca(pulid_state["id"], hid)
            return enc, hid
        return hook

    transformer.register_forward_pre_hook(reset_hook)
    for i, block in enumerate(transformer.transformer_blocks):
        block.register_forward_hook(make_hook(i, double_interval), with_kwargs=True)
    for i, block in enumerate(transformer.single_transformer_blocks):
        block.register_forward_hook(make_hook(i, single_interval), with_kwargs=True)
    print(f"PuLID hooks instalados: {len(transformer.transformer_blocks)} dobles + "
          f"{len(transformer.single_transformer_blocks)} simples, pulid_ca={len(transformer.pulid_ca)}")


def aplicar_posproceso_piel(image, nivel):
    """Suaviza brillo/nitidez de la piel con grano fino. Nunca rompe la generación: ante
    cualquier problema devuelve la imagen original y el motivo."""
    try:
        detector = getattr(pulid_pipe, "app", None) if pulid_pipe is not None else None
        if detector is None:
            return image, "omitido (sin detector facial)"
        from skin_postprocess import suavizar_piel
        bgr = np.array(image.convert("RGB"))[:, :, ::-1].copy()
        faces = detector.get(bgr)
        if not faces:
            return image, "omitido (no se detectó rostro)"
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        out, info = suavizar_piel(image, face.bbox, nivel)
        if not info.get("aplicado"):
            return image, f"omitido ({info.get('motivo')})"
        return out, nivel
    except Exception as e:
        print(f"WARN: posproceso de piel falló ({type(e).__name__}: {e}) — se entrega sin posproceso")
        traceback.print_exc()
        return image, "omitido (error)"


def load_pulid():
    global pulid_pipe

    if not os.path.exists(PULID_PATH):
        print(f"WARN: PuLID no encontrado en {PULID_PATH}")
        print("       Para activarlo: descarga pulid_flux_v0.9.1.safetensors en /runpod-volume/models/pulid/")
        return

    try:
        # Limpiar cache corrupta de EVA-CLIP antes de cargar PuLID
        import shutil
        hf_home = os.environ.get('HF_HOME', '/runpod-volume/cache')
        eva_clip_dir = os.path.join(hf_home, 'hub', 'models--QuanSun--EVA-CLIP')
        if os.path.exists(eva_clip_dir):
            for root_d, dirs, files in os.walk(eva_clip_dir):
                for fname in files:
                    if fname.endswith('.pt'):
                        fpath = os.path.join(root_d, fname)
                        size = os.path.getsize(fpath)
                        if size < EVA_CLIP_MIN_BYTES:  # EVA02-CLIP-L-336 válido pesa ~856MB; vacío/truncado = corrupto
                            print(f"[PuLID] Eliminando EVA-CLIP corrupto: {fpath} ({size/1e6:.1f}MB)")
                            os.remove(fpath)
        # Limpiar cache alternativa en /root/.cache/clip si existe
        for d in ['/root/.cache/clip', '/root/.cache/open_clip']:
            if os.path.exists(d):
                for root_d, dirs, files in os.walk(d):
                    for fname in files:
                        if fname.endswith('.pt'):
                            fpath = os.path.join(root_d, fname)
                            if os.path.getsize(fpath) < EVA_CLIP_MIN_BYTES:
                                print(f"[PuLID] Cache EVA-CLIP corrupto eliminado: {fpath}")
                                os.remove(fpath)

        sys.path.insert(0, '/app/PuLID')
        from pulid.pipeline_flux import PuLIDPipeline

        print(f"Inicializando PuLID FLUX desde {PULID_PATH}...")
        # PuLIDPipeline recibe el transformer (dit), no el pipeline completo
        pulid_pipe = PuLIDPipeline(pipe.transformer, device='cuda', weight_dtype=torch.bfloat16)
        pulid_pipe.load_pretrain(pretrain_path=PULID_PATH)
        install_pulid_hooks(pipe.transformer)
        # Imprimir métodos disponibles para diagnóstico
        methods = [m for m in dir(pulid_pipe) if not m.startswith('_')]
        print(f"PuLID métodos disponibles: {methods}")
        print("PuLID FLUX OK — consistencia facial activada.")
    except ImportError as e:
        print(f"WARN: PuLID ImportError: {e}")
        pulid_pipe = None
    except Exception as e:
        print(f"WARN: Error cargando PuLID: {type(e).__name__}: {e}")
        traceback.print_exc()
        pulid_pipe = None


def handler(job):
    try:
        job_input = job["input"]

        # Diagnóstico del volumen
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
            return {
                "dirs": result.stdout,
                "sizes": sizes.stdout,
                "pulid_model_exists": os.path.exists(PULID_PATH),
                "pulid_loaded": pulid_pipe is not None,
                "reference_face_exists": os.path.exists(REFERENCE_FACE_PATH),
            }

        # Guardar cara de referencia en el volumen
        if job_input.get("action") == "save_reference_face":
            img_b64 = job_input.get("image_b64", "")
            if not img_b64:
                return {"error": "Se requiere image_b64 con la imagen en base64"}
            img_bytes = base64.b64decode(img_b64)
            with open(REFERENCE_FACE_PATH, "wb") as f:
                f.write(img_bytes)
            size_kb = len(img_bytes) // 1024
            print(f"Cara de referencia guardada: {REFERENCE_FACE_PATH} ({size_kb} KB)")
            return {"saved": REFERENCE_FACE_PATH, "size_kb": size_kb}

        # Parámetros de generación
        seed = job_input.get("seed", None)
        generator = torch.Generator("cuda").manual_seed(seed) if seed is not None else None

        prompt = job_input.get("prompt", "")
        width = job_input.get("width", 1024)
        height = job_input.get("height", 1024)
        steps = job_input.get("num_inference_steps", 28)
        guidance = job_input.get("guidance_scale", 3.5)
        lora_scale = job_input.get("lora_scale", 0.9)
        id_scale = job_input.get("id_scale", 0.8)
        use_pulid = job_input.get("use_pulid", True)
        # Posproceso de piel: "suave" (por defecto), "media" o "off"
        postprocess = job_input.get("postprocess", "suave")
        if postprocess in (False, None, "off", "none", ""):
            postprocess = "off"
        elif postprocess not in ("suave", "media"):
            return {"error": f"postprocess inválido: {postprocess!r} (usa 'suave', 'media' u 'off')"}

        # Cargar cara de referencia para PuLID
        id_image = None
        if use_pulid and pulid_pipe is not None:
            ref_b64 = job_input.get("reference_face", None)
            if ref_b64:
                img_bytes = base64.b64decode(ref_b64)
                id_image = Image.open(BytesIO(img_bytes)).convert("RGB")
                print("Cara de referencia recibida desde request (base64)")
            elif os.path.exists(REFERENCE_FACE_PATH):
                id_image = Image.open(REFERENCE_FACE_PATH).convert("RGB")
                print(f"Cara de referencia cargada desde volumen")
            else:
                print("WARN: Sin cara de referencia — usando generación estándar")

        t0 = time.time()
        result_image = None
        used_pulid = False

        if id_image is not None and pulid_pipe is not None:
            print(f"[PuLID] '{prompt}' | {width}x{height} | steps={steps} | id_scale={id_scale}")
            try:
                generator = torch.Generator(device='cpu')
                if seed is not None:
                    generator.manual_seed(seed)

                # 1. Extraer embedding facial con PuLID
                id_embedding, uncond_id_embedding = pulid_pipe.get_id_embedding(np.array(id_image), cal_uncond=False)

                # 2. Generar con FluxPipeline; los hooks de PuLID leen el embedding de pulid_state
                #    ('scale' en joint_attention_kwargs es la escala de la LoRA, no la de PuLID)
                pulid_state["id"] = id_embedding
                pulid_state["weight"] = id_scale
                pulid_state["idx"] = 0
                try:
                    output = pipe(
                        prompt=prompt,
                        width=width,
                        height=height,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        generator=generator,
                        joint_attention_kwargs={"scale": lora_scale},
                    )
                finally:
                    injected = pulid_state["idx"]
                    pulid_state["id"] = None
                result_image = output.images[0]
                print(f"PuLID inyecciones en el último paso: {injected} (esperado {PULID_EXPECTED_INJECTIONS})")
                if injected != PULID_EXPECTED_INJECTIONS:
                    raise RuntimeError(f"PuLID no se aplicó completo: {injected}/{PULID_EXPECTED_INJECTIONS} inyecciones")
                used_pulid = True
                print("Generación PuLID OK")
            except Exception as e:
                print(f"WARN: PuLID falló ({type(e).__name__}: {e}) — fallback a estándar")
                traceback.print_exc()
                id_image = None

        if result_image is None:
            # Generación estándar sin PuLID
            print(f"[Estándar] '{prompt}' | {width}x{height} | steps={steps} | guidance={guidance} | lora_scale={lora_scale}")
            output = pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                joint_attention_kwargs={"scale": lora_scale},
                generator=generator,
            )
            result_image = output.images[0]

        t1 = time.time()
        elapsed = round(t1 - t0, 1)
        mode = "pulid" if used_pulid else "standard"
        print(f"Inferencia completada en {elapsed}s | modo={mode}")

        skin_result = "off"
        if postprocess != "off":
            result_image, skin_result = aplicar_posproceso_piel(result_image, postprocess)
            print(f"Posproceso de piel: {skin_result}")

        buffered = BytesIO()
        result_image.save(buffered, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        print(f"Imagen codificada: {len(img_b64) // 1024} KB (base64)")

        return {
            "image": img_b64,
            "mode": mode,
            "skin_postprocess": skin_result,
            "inference_time": elapsed,
        }

    except Exception as e:
        print(f"ERROR en handler: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    load_model()
    runpod.serverless.start({"handler": handler})
