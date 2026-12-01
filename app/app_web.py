"""Fase 6: aplicación web con Gradio (foto desde la cámara o subida de archivo).

Uso:  python app/app_web.py            -> abre http://127.0.0.1:7860
      python app/app_web.py --compartir -> además crea un enlace público temporal de Gradio
También sirve como base para publicar en Hugging Face Spaces.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inferencia import Predictor  # noqa: E402
from src.mano import RecortadorMano  # noqa: E402


def construir(motor="onnx"):
    import gradio as gr
    pred = Predictor(motor, con_mano=False)
    rec = RecortadorMano(modo="imagen", confianza=0.4)
    pred.recortador = rec

    def clasificar(imagen):
        if imagen is None:
            return {}, None
        rgb = np.asarray(imagen.convert("RGB")) if hasattr(imagen, "convert") else imagen[..., :3]
        rgb = np.ascontiguousarray(rgb)
        puntos = rec.detectar(rgb)
        if puntos is None:
            return {"nothing (no se detectó una mano)": 1.0}, None
        from src.mano import caja_cuadrada, preparar_imagen
        from PIL import Image
        img = Image.fromarray(rgb)
        caja = caja_cuadrada(puntos, img.width, img.height)
        recorte, _ = preparar_imagen(img.crop(caja), None, quitar_marco=False)
        p = pred.probabilidades(recorte)
        orden = np.argsort(-p)[:5]
        vista = img.copy(); ImageDraw.Draw(vista).rectangle(caja, outline=(60, 194, 176), width=5)
        return {pred.clases[i]: float(p[i]) for i in orden}, vista

    kw = dict(
        fn=clasificar,
        inputs=gr.Image(sources=["webcam", "upload"], type="numpy", label="Haz una seña o sube una foto"),
        outputs=[gr.Label(num_top_classes=5, label="Letra reconocida"), gr.Image(label="Mano detectada")],
        title="Sistema inteligente basado en arquitectura Transformer para el reconocimiento del alfabeto en lengua de señas",
        description="Vision Transformer con transfer learning, entrenado con el dataset ASL Alphabet. "
                    "Usa el alfabeto de la lengua de señas americana (ASL).")
    if _gradio_mayor() >= 5:
        kw["flagging_mode"] = "never"
    else:
        kw["allow_flagging"] = "never"
    return gr.Interface(**kw)


def _gradio_mayor():
    import gradio as gr
    try:
        return int(gr.__version__.split(".")[0])
    except Exception:
        return 5


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--motor", default="onnx", choices=["torch", "onnx", "openvino"])
    ap.add_argument("--compartir", action="store_true")
    a = ap.parse_args()
    construir(a.motor).launch(share=a.compartir)
