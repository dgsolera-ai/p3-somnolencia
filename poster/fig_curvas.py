"""Curvas de sensibilidad frente a falsas alarmas, a tamaño de póster.

Misma figura que results/figuras/curvas_sens_fa.png, redibujada con el estilo del póster.
Lee los puntos ya calculados en results/curvas.csv (no recalcula nada) y usa la misma
frontera de src/analisis/curvas.py. El punto grande es la configuración por defecto
(umbral 0,5 y 3 ventanas) evaluada con evaluar() sobre todas las ventanas juntas, como en
src/analisis/curvas.py (la tabla del póster da la media por pliegue, por eso difiere en
centésimas); en la GRU, media ± desv. de 5 semillas.

Uso (desde la raíz del repositorio):
    python -m poster.fig_curvas
"""
import matplotlib.pyplot as plt
import pandas as pd

from poster import estilo
from src.analisis.curvas import ficheros_de, frontera
from src.comun.metricas import evaluar
from src.comun.ventanas import leer_config

MARCADOR = {"baseline": "o", "clasico": "s", "gru": "^"}


def main():
    estilo.aplicar()
    cfg = leer_config()
    curvas = pd.read_csv("results/curvas.csv")
    curvas = curvas[~curvas["degenerado"]]

    fig, ax = plt.subplots(figsize=(estilo.ANCHO_COLUMNA, 112 * estilo.MM), layout="constrained")
    for modelo in ["gru", "clasico", "baseline"]:      # la GRU debajo, el método base encima
        color = estilo.COLOR_MODELO[modelo]
        tabla = curvas[curvas["modelo"] == modelo]
        semillas = tabla["semilla"].dropna().unique()
        if len(semillas):
            for i, s in enumerate(sorted(semillas)):
                f = frontera(tabla[tabla["semilla"] == s])
                ax.plot(f["fa_por_hora"], f["recall"], color=color, lw=1.5, alpha=0.45,
                        label=estilo.NOMBRE_MODELO[modelo] if i == 0 else None)
        else:
            f = frontera(tabla)
            ax.plot(f["fa_por_hora"], f["recall"], color=color, lw=3,
                    label=estilo.NOMBRE_MODELO[modelo])

        defecto = pd.DataFrame([evaluar(pd.read_csv(r), cfg) for _, r in ficheros_de(modelo)])
        fa, rec = defecto["fa_por_hora"].mean(), defecto["recall"].mean()
        if len(defecto) > 1:
            ax.errorbar([fa], [rec], xerr=[defecto["fa_por_hora"].std()],
                        yerr=[defecto["recall"].std()], color=estilo.TINTA, lw=1.5, capsize=5,
                        zorder=4)
        ax.scatter([fa], [rec], s=260, color=color, marker=MARCADOR[modelo],
                   edgecolors=estilo.TINTA, linewidths=2, zorder=5)
        print(f"{modelo}: por defecto {fa:.2f} FA/h, sensibilidad {rec:.3f}")

    ax.set_xlabel("Falsas alarmas por hora (vídeos de alerta)")
    ax.set_ylabel("Sensibilidad")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0,2", "0,4", "0,6", "0,8", "1"])
    lineas, nombres = ax.get_legend_handles_labels()
    leyenda = ax.legend(lineas[::-1], nombres[::-1], loc="lower right", handlelength=1.6,
                        title="Punto grande: umbral 0,5\ny 3 ventanas seguidas",
                        title_fontsize=estilo.TEXTO, alignment="left",
                        frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    leyenda.get_title().set_color(estilo.GRIS)
    for linea in leyenda.get_lines():
        linea.set_linewidth(4)
        linea.set_alpha(1)
    estilo.guardar(fig, "curvas")


if __name__ == "__main__":
    main()
