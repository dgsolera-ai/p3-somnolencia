"""Métricas comunes (contrato C6) a partir de un fichero de predicciones (contrato C5).

Todos los modelos se evalúan con esta misma función: nadie calcula métricas por su cuenta.

Uso típico:
    preds = pd.read_csv("results/preds_baseline.csv")
    print(evaluar(preds))
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.comun.ventanas import leer_config

COLUMNAS_PREDS = ["persona", "pliegue", "clase", "ventana_ini_s", "prob_somnolencia"]
CLASE_POSITIVA = 10


def decision_suavizada(preds, umbral=0.5, n_consecutivas=3):
    """Aviso en una ventana solo si ella y las n-1 anteriores del mismo vídeo superan el umbral.

    Filtra detecciones aisladas (un parpadeo raro, una mirada) a costa de avisar algo más tarde.
    """
    p = preds.sort_values(["persona", "clase", "ventana_ini_s"]).copy()
    positiva = (p["prob_somnolencia"] >= umbral).astype(int)
    seguidas = positiva.groupby([p["persona"], p["clase"]]).transform(
        lambda s: s.rolling(n_consecutivas, min_periods=n_consecutivas).sum())
    p["aviso"] = (seguidas == n_consecutivas).astype(int)
    return p


def evaluar(preds, cfg=None, umbral=0.5, fps=None):
    """Devuelve el diccionario de métricas del contrato C6."""
    cfg = cfg or leer_config()
    p = decision_suavizada(preds, umbral, cfg["ventanas_consecutivas"])
    real = (p["clase"] == CLASE_POSITIVA).astype(int)
    aviso = p["aviso"]

    vp = int(((aviso == 1) & (real == 1)).sum())
    fp = int(((aviso == 1) & (real == 0)).sum())
    fn = int(((aviso == 0) & (real == 1)).sum())
    precision = vp / (vp + fp) if vp + fp else 0.0
    recall = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # Falsas alarmas por hora: avisos NUEVOS (paso de 0 a 1) en vídeos de alerta.
    alerta = p[p["clase"] == 0]
    inicios = alerta.groupby(["persona", "clase"])["aviso"].apply(
        lambda s: int(((s.diff().fillna(s.iloc[0])) == 1).sum()))
    horas = alerta.groupby(["persona", "clase"])["ventana_ini_s"].max().add(cfg["ventana_s"]).sum() / 3600
    fa_hora = inicios.sum() / horas if horas else float("nan")

    # Latencia: segundos hasta el primer aviso en cada vídeo de somnolencia (fin de esa ventana).
    somn = p[p["clase"] == CLASE_POSITIVA]
    primeros = somn[somn["aviso"] == 1].groupby("persona")["ventana_ini_s"].min() + cfg["ventana_s"]
    n_videos = somn["persona"].nunique()

    return {
        "f1": round(f1, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "fa_por_hora": round(fa_hora, 2),
        "latencia_s": round(primeros.mean(), 1) if len(primeros) else float("nan"),
        "videos_detectados": f"{len(primeros)}/{n_videos}",
        "fps": fps,
    }


def evaluar_por_pliegue(preds, cfg=None, umbral=0.5, fps=None):
    """Tabla con una fila por pliegue de test, más la media y la desviación."""
    filas = [{"pliegue": k, **evaluar(g, cfg, umbral, fps)} for k, g in preds.groupby("pliegue")]
    tabla = pd.DataFrame(filas).set_index("pliegue")
    numericas = tabla.select_dtypes("number").drop(columns="fps", errors="ignore")
    tabla.loc["media"] = numericas.mean().round(3)
    tabla.loc["desv"] = numericas.std().round(3)
    return tabla


def guardar_preds(preds, modelo, carpeta="results"):
    """Comprueba el formato C5 y escribe results/preds_{modelo}.csv."""
    faltan = set(COLUMNAS_PREDS) - set(preds.columns)
    if faltan:
        raise ValueError(f"Faltan columnas del contrato C5: {faltan}")
    if not preds["prob_somnolencia"].between(0, 1).all():
        raise ValueError("prob_somnolencia debe estar entre 0 y 1")
    Path(carpeta).mkdir(exist_ok=True)
    ruta = Path(carpeta) / f"preds_{modelo}.csv"
    preds[COLUMNAS_PREDS].to_csv(ruta, index=False)
    return ruta