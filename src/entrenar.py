"""Fase 4 de CRISP-DM: modelado (entrenamiento con transfer learning).

Modos:
  online  (por defecto para el ViT): cada época pasa las imágenes con aumento de datos por el backbone
          congelado y entrena solo la cabeza.
  cache   (rápido, para la comparación con ResNet50): extrae una vez las características de todas las
          imágenes y entrena la cabeza sobre ellas, sin aumento de datos.

Uso:  python -m src.entrenar --backbone vit
      python -m src.entrenar --backbone resnet50 --modo cache
"""
import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .datos import cargadores
from .modelo import construir_backbone, construir_cabeza, contar_parametros, guardar_cabeza


def fijar_semilla(s=config.SEMILLA):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dispositivo_disponible():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    print("AVISO: no se detectó GPU con CUDA; el entrenamiento en CPU será muy lento.")
    return torch.device("cpu")


def _autocast(disp):
    return torch.autocast(device_type="cuda", dtype=torch.float16) if disp.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)


@torch.no_grad()
def extraer(backbone, x, disp):
    with _autocast(disp):
        return backbone(x.to(disp, non_blocking=True)).float()


def _programador(opt, pasos_totales, calentamiento):
    def f(paso):
        if paso < calentamiento:
            return (paso + 1) / calentamiento
        prog = (paso - calentamiento) / max(1, pasos_totales - calentamiento)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _evaluar_cabeza(cabeza, lotes, criterio):
    cabeza.eval(); perdida = aciertos = total = 0
    with torch.no_grad():
        for f, y in lotes:
            logits = cabeza(f)
            perdida += criterio(logits, y).item() * len(y)
            aciertos += (logits.argmax(1) == y).sum().item(); total += len(y)
    return perdida / total, aciertos / total


def entrenar(backbone="vit", modo="online", epocas=None, batch=config.BATCH, lr=config.LR, workers=config.NUM_WORKERS):
    fijar_semilla(); config.asegurar_carpetas()
    disp = dispositivo_disponible()
    epocas = epocas or (config.EPOCAS if modo == "online" else config.EPOCAS_CACHE)
    print(f"Backbone: {backbone} | modo: {modo} | épocas: {epocas} | dispositivo: {disp}"
          + (f" ({torch.cuda.get_device_name(0)})" if disp.type == "cuda" else ""))

    bb = construir_backbone(backbone).to(disp)
    cabeza = construir_cabeza(bb.dim).to(disp)
    tot_bb, _ = contar_parametros(bb); tot_c, entr_c = contar_parametros(cabeza)
    print(f"Parámetros del backbone (congelados): {tot_bb:,}")
    print(f"Parámetros de la cabeza (entrenables): {entr_c:,}  ->  {100*entr_c/(tot_bb+tot_c):.3f} % del total")

    dl = cargadores(backbone, batch=batch, workers=workers, aumentar=(modo == "online"))
    criterio = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    opt = torch.optim.AdamW(cabeza.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)

    # Validación: características fijas (se calculan una vez)
    t0 = time.time()
    val = [(extraer(bb, x, disp), y.to(disp)) for x, y in dl["val"]]
    print(f"Características de validación extraídas en {time.time()-t0:.0f} s")

    if modo == "cache":
        t0 = time.time()
        feats, ys = [], []
        for x, y in dl["train"]:
            feats.append(extraer(bb, x, disp)); ys.append(y.to(disp))
        F, Y = torch.cat(feats), torch.cat(ys)
        print(f"Características de entrenamiento extraídas en {time.time()-t0:.0f} s: {tuple(F.shape)}")
        pasos_epoca = math.ceil(len(Y) / batch)
    else:
        pasos_epoca = len(dl["train"])
    sched = _programador(opt, pasos_epoca * epocas, calentamiento=min(200, pasos_epoca))

    historial, mejor, t_total = [], -1.0, time.time()
    for ep in range(1, epocas + 1):
        cabeza.train(); t0 = time.time(); perd = acie = tot = 0
        if modo == "cache":
            perm = torch.randperm(len(Y), device=disp)
            iterador = ((F[perm[i:i+batch]], Y[perm[i:i+batch]]) for i in range(0, len(Y), batch))
        else:
            iterador = ((extraer(bb, x, disp), y.to(disp, non_blocking=True)) for x, y in dl["train"])
        for i, (f, y) in enumerate(iterador, 1):
            logits = cabeza(f); loss = criterio(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            perd += loss.item() * len(y); acie += (logits.argmax(1) == y).sum().item(); tot += len(y)
            if modo == "online" and i % 200 == 0:
                print(f"   época {ep} paso {i}/{pasos_epoca}  pérdida {perd/tot:.4f}  exactitud {acie/tot:.4f}", flush=True)
        vl, va = _evaluar_cabeza(cabeza, val, criterio)
        fila = {"epoca": ep, "perdida_train": perd / tot, "exactitud_train": acie / tot,
                "perdida_val": vl, "exactitud_val": va, "segundos": time.time() - t0}
        historial.append(fila)
        marca = ""
        if va > mejor:
            mejor = va
            guardar_cabeza(cabeza, backbone, bb.dim, extra={"epoca": ep, "exactitud_val": va, "modo": modo})
            marca = "  <- mejor, guardado"
        print(f"Época {ep}/{epocas}: train {acie/tot:.4f} | val {va:.4f} | pérdida val {vl:.4f} | {fila['segundos']:.0f} s{marca}", flush=True)

    h = pd.DataFrame(historial)
    h.to_csv(config.TABLAS / f"historial_{backbone}.csv", index=False)
    resumen = {"backbone": backbone, "modo": modo, "epocas": epocas, "batch": batch, "lr": lr,
               "mejor_exactitud_val": mejor, "minutos": (time.time() - t_total) / 60,
               "parametros_backbone": tot_bb, "parametros_entrenables": entr_c,
               "gpu": torch.cuda.get_device_name(0) if disp.type == "cuda" else "cpu"}
    with open(config.REPORTES / f"entrenamiento_{backbone}.json", "w", encoding="utf-8") as fp:
        json.dump(resumen, fp, ensure_ascii=False, indent=2)
    graficar_historial(h, backbone)
    print(f"Mejor exactitud de validación: {mejor:.4f} | tiempo total {resumen['minutos']:.1f} min")
    return h, resumen


def graficar_historial(h, backbone):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h.epoca, h.perdida_train, "o-", label="Entrenamiento"); ax[0].plot(h.epoca, h.perdida_val, "o-", label="Validación")
    ax[0].set_title("Pérdida"); ax[0].set_xlabel("Época"); ax[0].legend()
    ax[1].plot(h.epoca, h.exactitud_train, "o-", label="Entrenamiento"); ax[1].plot(h.epoca, h.exactitud_val, "o-", label="Validación")
    ax[1].set_title("Exactitud"); ax[1].set_xlabel("Época"); ax[1].legend()
    for a in ax: a.grid(alpha=.3); a.spines[["top", "right"]].set_visible(False)
    plt.suptitle(f"Curvas de entrenamiento ({backbone})"); plt.tight_layout()
    plt.savefig(config.FIGURAS / f"fase4_curvas_{backbone}.png", dpi=150)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="vit", choices=list(config.BACKBONES))
    ap.add_argument("--modo", default=None, choices=["online", "cache"])
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--batch", type=int, default=config.BATCH)
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    a = ap.parse_args()
    modo = a.modo or ("online" if a.backbone == "vit" else "cache")
    entrenar(a.backbone, modo, a.epocas, a.batch, workers=a.workers)
