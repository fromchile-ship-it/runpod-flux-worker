"""Posproceso de piel: reduce brillos y nitidez en rostro/cuello y agrega grano fino.

Solo PIL + numpy + scipy. La zona de trabajo (ROI) se deriva del bbox del rostro
detectado (insightface); dentro de ella la piel se segmenta por color YCbCr.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_opening, binary_closing

# nivel -> (quita_brillo, suavizado, grano_piel, grano_global)
NIVELES = {
    "suave": (0.30, 0.20, 1.0, 1.0),
    "media": (0.50, 0.30, 1.8, 1.5),
}


def roi_desde_bbox(bbox, shape):
    """bbox (x0, y0, x1, y1) del rostro -> ROI con frente y cuello, recortada a la imagen."""
    x0, y0, x1, y1 = [float(v) for v in bbox]
    w, h = x1 - x0, y1 - y0
    rx0 = int(max(0, x0 - 0.20 * w))
    rx1 = int(min(shape[1], x1 + 0.20 * w))
    ry0 = int(max(0, y0 - 0.25 * h))
    ry1 = int(min(shape[0], y1 + 0.25 * h))
    return rx0, ry0, rx1, ry1


def mascara_piel(y, cb, cr, roi):
    b = (cb > 77) & (cb < 127) & (cr > 133) & (cr < 172) & (y > 70)
    b = binary_opening(b, structure=np.ones((3, 3)), iterations=2)  # quita mechones finos de pelo
    b = binary_closing(b, structure=np.ones((3, 3)), iterations=3)  # rellena huecos pequeños
    m = b.astype(np.float32)
    box = np.zeros(y.shape, np.float32)
    x0, y0, x1, y1 = roi
    box[y0:y1, x0:x1] = 1.0
    m = gaussian_filter(m, 3) * gaussian_filter(box, 8)
    return np.clip(m * 1.6, 0, 1)


def suavizar_piel(img, bbox, nivel="suave", seed=1):
    """Devuelve (imagen, info). Si no hay piel suficiente en la ROI, devuelve la imagen sin cambios."""
    if nivel not in NIVELES:
        raise ValueError(f"nivel desconocido: {nivel} (usa {list(NIVELES)})")
    shine_k, soft, g_piel, g_glob = NIVELES[nivel]

    ycc = np.asarray(img.convert("YCbCr"), dtype=np.float32)
    Y, Cb, Cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    roi = roi_desde_bbox(bbox, Y.shape)
    m = mascara_piel(Y, Cb, Cr, roi)
    pix = int((m > 0.5).sum())
    if pix < 500:
        return img, {"aplicado": False, "motivo": f"poca piel detectada ({pix} px)"}

    w = gaussian_filter(m, 12) + 1e-6

    # 1) brillos: baja lo que supera el promedio local y el percentil 85 de la piel
    low = gaussian_filter(Y * m, 12) / w
    hi_local = np.clip(Y - low, 0, None)
    p = np.percentile(Y[m > 0.5], 85)
    hi_abs = np.clip(Y - p, 0, None)
    quita = shine_k * (0.5 * hi_local + 0.35 * hi_abs)
    Y2 = Y - m * quita
    # los brillos son blanquecinos: lleva el croma hacia el promedio local de la piel
    cb_low = gaussian_filter(Cb * m, 12) / w
    cr_low = gaussian_filter(Cr * m, 12) / w
    wt = np.clip(quita / 20.0, 0, 1) * m
    Cb2 = Cb + wt * (cb_low - Cb)
    Cr2 = Cr + wt * (cr_low - Cr)

    # 2) suaviza la nitidez solo en piel
    Yb = gaussian_filter(Y2, 1.2)
    Y2 = Y2 * (1 - soft * m) + Yb * (soft * m)

    # 3) grano: microtextura en piel + grano global fino, mayor en medios tonos
    rng = np.random.default_rng(seed)
    mid = np.clip(4 * (Y2 / 255) * (1 - Y2 / 255), 0.3, 1.0)
    n1 = gaussian_filter(rng.standard_normal(Y.shape).astype(np.float32), 0.7)
    n1 /= n1.std()
    n2 = gaussian_filter(rng.standard_normal(Y.shape).astype(np.float32), 0.6)
    n2 /= n2.std()
    Y2 = Y2 + n1 * g_piel * m * mid + n2 * g_glob * mid

    out = np.stack([Y2, Cb2, Cr2], -1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "YCbCr").convert("RGB"), {"aplicado": True, "nivel": nivel, "px_piel": pix}
