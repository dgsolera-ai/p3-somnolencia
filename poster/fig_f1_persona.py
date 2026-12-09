"""F1 por persona del método base y del modelo clásico, separando somnolencia evidente y sutil.

Lee results/por_persona.csv (src/analisis/por_persona.py). Una persona tiene somnolencia
"evidente" si en su vídeo de somnolencia el cierre máximo medio por ventana llega a 1 s;
si no, "sutil". La línea discontinua de cada grupo es la media del grupo para cada modelo.

Uso (desde la raíz del repositorio):
    python -m poster.fig_f1_persona
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster import estilo

MODELOS = ["baseline", "clasico"]


def main():
    estilo.aplicar()
    tabla = pd.read_csv("results/por_persona.csv")
    grupos = ["evidente", "sutil"]
    tabla["tipo"] = pd.Categorical(tabla["tipo"], grupos)
    tabla = tabla.sort_values(["tipo", "cierre_max_c10_s"], ascending=[True, False])

    hueco = 1.2                                        # separación entre los dos grupos
    x = np.arange(len(tabla)) + np.where(tabla["tipo"] == "sutil", hueco, 0)
    ancho = 0.4

    fig, ax = plt.subplots(figsize=(estilo.ANCHO_COLUMNA, 115 * estilo.MM), layout="constrained")
    for k, modelo in enumerate(MODELOS):
        color = estilo.COLOR_MODELO[modelo]
        ax.bar(x + (k - 0.5) * ancho, tabla[f"f1_{modelo}"], ancho, color=color,
               label=estilo.NOMBRE_MODELO[modelo])
        for g in grupos:
            en_g = (tabla["tipo"] == g).to_numpy()
            media = tabla.loc[en_g, f"f1_{modelo}"].mean()
            ax.hlines(media, x[en_g].min() - 0.5, x[en_g].max() + 0.5, color=color, lw=2.5,
                      linestyles="--", zorder=3)
            print(f"{modelo} {g}: media F1 = {media:.3f} ({en_g.sum()} personas)")

    for g in grupos:
        en_g = (tabla["tipo"] == g).to_numpy()
        n = en_g.sum()
        ax.text(x[en_g].mean(), 1.03, f"{g.capitalize()} ({n} personas)", ha="center",
                va="bottom", fontsize=estilo.EJES, fontweight="bold")
    ax.axvline((x[tabla["tipo"] == "evidente"].max() + x[tabla["tipo"] == "sutil"].min()) / 2,
               color=estilo.GRIS, lw=1.2)

    ax.set_xticks(x, tabla["persona"], fontsize=estilo.TEXTO, rotation=90)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_xlabel("Persona, de más a menos cierre máximo")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_xlim(x.min() - 0.7, x.max() + 0.7)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, handlelength=1.2,
              handles=ax.get_legend_handles_labels()[0] + [plt.Line2D([], [], color=estilo.GRIS,
                                                                       ls="--", lw=2.5)],
              labels=ax.get_legend_handles_labels()[1] + ["media del grupo"])
    estilo.guardar(fig, "f1_por_persona")


if __name__ == "__main__":
    main()
