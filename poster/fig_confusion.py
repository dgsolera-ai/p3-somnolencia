"""Matriz de confusión del método base y del modelo clásico (figura del póster).

A nivel de ventana, DESPUÉS de la decisión suavizada (umbral 0,5 y 3 ventanas seguidas),
con las ventanas de test de los 5 pliegues juntas. Cada celda: recuento y % de su fila.

Uso (desde la raíz del repositorio):
    python -m poster.fig_confusion
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from poster import estilo
from src.comun.metricas import CLASE_POSITIVA, decision_suavizada
from src.comun.ventanas import leer_config

MODELOS = ["baseline", "clasico"]
CLASES = ["Alerta", "Somnolencia"]


def matriz(modelo, cfg):
    preds = pd.read_csv(f"results/preds_{modelo}.csv")
    p = decision_suavizada(preds, 0.5, cfg["ventanas_consecutivas"])
    real = (p["clase"] == CLASE_POSITIVA).astype(int)
    m = pd.crosstab(real, p["aviso"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    return m.to_numpy()


def main():
    estilo.aplicar()
    cfg = leer_config()
    fig, ejes = plt.subplots(1, 2, figsize=(estilo.ANCHO_COLUMNA, 92 * estilo.MM),
                             layout="constrained")
    for ax, modelo in zip(ejes, MODELOS):
        m = matriz(modelo, cfg)
        fila = m / m.sum(axis=1, keepdims=True)
        color = estilo.COLOR_MODELO[modelo]
        cmap = LinearSegmentedColormap.from_list(modelo, ["#ffffff", color])
        ax.imshow(fila, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                oscuro = fila[i, j] > 0.55
                ax.text(j, i - 0.12, f"{m[i, j]}", ha="center", va="center", fontsize=22,
                        fontweight="bold", color="white" if oscuro else estilo.TINTA)
                ax.text(j, i + 0.2, f"{estilo.coma(100 * fila[i, j], 0)} %", ha="center",
                        va="center", fontsize=estilo.TEXTO,
                        color="white" if oscuro else estilo.GRIS)
        ax.set_title(estilo.NOMBRE_MODELO[modelo], color=color, loc="center")
        ax.set_xticks([0, 1], ["Sin aviso", "Aviso"])
        ax.set_yticks([0, 1], CLASES if ax is ejes[0] else ["", ""],
                      rotation=90, va="center")
        ax.tick_params(length=0)
        ax.grid(False)
        for lado in ax.spines.values():
            lado.set_visible(False)
        print(f"{modelo}: VN={m[0, 0]} FP={m[0, 1]} FN={m[1, 0]} VP={m[1, 1]}")
    ejes[0].set_ylabel("Vídeo real")
    fig.supxlabel("Decisión del espejo (3 ventanas seguidas)", fontsize=estilo.EJES)
    estilo.guardar(fig, "confusion")


if __name__ == "__main__":
    main()
