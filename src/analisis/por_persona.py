"""Análisis por persona: ¿dónde fallan los modelos?

Calcula las métricas de cada persona con cada modelo y las cruza con lo evidente
que es su somnolencia (cierre máximo medio en su vídeo de clase 10).

Escribe:
  results/por_persona.csv
  results/figuras/f1_por_persona.png
  results/figuras/fa_por_persona.png

Uso (desde la raíz del repositorio, después de baseline.py y clasico.py):
    python -m src.analisis.por_persona
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.comun.metricas import evaluar
from src.comun.ventanas import caracteristicas_ventanas, cargar_features, leer_config

MODELOS = {"baseline": "Método base", "clasico": "Modelo clásico"}
COLORES = {"baseline": "#2a78d6", "clasico": "#eb6834"}  # paleta validada para daltonismo
CIERRE_EVIDENTE_S = 1.0  # cierre máximo medio en clase 10 a partir del cual la somnolencia es "evidente"


def tipo_de_somnolencia(cfg):
    """Clasifica a cada persona según lo visible que es su somnolencia."""
    v = caracteristicas_ventanas(cargar_features(), cfg)
    cierre = v[v["clase"] == 10].groupby("persona")["cierre_max_s"].mean()
    return pd.DataFrame({
        "cierre_max_c10_s": cierre.round(2),
        "tipo": np.where(cierre >= CIERRE_EVIDENTE_S, "evidente", "sutil"),
    })


def metricas_por_persona(cfg):
    filas = []
    for modelo in MODELOS:
        preds = pd.read_csv(f"results/preds_{modelo}.csv")
        for persona, g in preds.groupby("persona"):
            m = evaluar(g, cfg)
            filas.append({"persona": persona, "modelo": modelo, "f1": m["f1"],
                          "fa_por_hora": m["fa_por_hora"], "latencia_s": m["latencia_s"]})
    return pd.DataFrame(filas)


def barras(tabla, columna, titulo, eje_y, ruta):
    personas = tabla.index.tolist()
    x = np.arange(len(personas))
    ancho = 0.38
    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
    for i, modelo in enumerate(MODELOS):
        ax.bar(x + (i - 0.5) * ancho, tabla[f"{columna}_{modelo}"], width=ancho - 0.03,
               color=COLORES[modelo], label=MODELOS[modelo])
    ax.set_xticks(x, [f"{p}\n({t})" for p, t in zip(personas, tabla["tipo"])], fontsize=9)
    ax.set_ylabel(eje_y, color="#52514e")
    ax.set_title(titulo, loc="left", fontsize=12, color="#1f1e1c")
    ax.grid(axis="y", color="#e5e4df", linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.18))
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)


def main():
    cfg = leer_config()
    tipo = tipo_de_somnolencia(cfg)
    largo = metricas_por_persona(cfg)
    ancho = largo.pivot(index="persona", columns="modelo",
                        values=["f1", "fa_por_hora", "latencia_s"])
    ancho.columns = [f"{metrica}_{modelo}" for metrica, modelo in ancho.columns]
    tabla = ancho.join(tipo).sort_values(["tipo", "cierre_max_c10_s"], ascending=[True, False])

    Path("results/figuras").mkdir(parents=True, exist_ok=True)
    tabla.to_csv("results/por_persona.csv")

    barras(tabla, "f1", "F1 por persona y modelo",
           "F1", "results/figuras/f1_por_persona.png")
    barras(tabla, "fa_por_hora", "Falsas alarmas por hora en el vídeo de alerta de cada persona",
           "Falsas alarmas por hora", "results/figuras/fa_por_persona.png")

    print(tabla.to_string())
    print("\nMedia por tipo de somnolencia:")
    print(tabla.groupby("tipo")[[c for c in tabla.columns if c.startswith(("f1_", "fa_"))]]
          .mean().round(2).to_string())
    print("\nFiguras en results/figuras/")


if __name__ == "__main__":
    main()