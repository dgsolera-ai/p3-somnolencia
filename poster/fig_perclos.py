"""Evolución del PERCLOS y del cierre máximo de una persona, con la decisión del método base.

Arriba el PERCLOS y abajo el cierre máximo de cada ventana de 60 s (cada 15 s), en el vídeo
de alerta y en el de somnolencia. Las líneas son los umbrales que aprendió el método base
SIN esa persona (pliegues de entrenamiento de su ronda, con la misma función ajustar_umbrales
de src/modelos/baseline.py); el método base avisa si se supera CUALQUIERA de los dos. La zona
sombreada es donde el espejo avisa de verdad: decision_suavizada sobre results/preds_baseline.csv
(3 ventanas positivas seguidas). Cada punto se dibuja al final de su ventana, que es cuando
el espejo la evalúa.

Uso (desde la raíz del repositorio):
    python -m poster.fig_perclos --persona p31
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from poster import estilo
from src.comun.metricas import decision_suavizada
from src.comun.particion import rondas
from src.comun.ventanas import caracteristicas_ventanas, cargar_features, leer_config
from src.modelos.baseline import ajustar_umbrales, aplicar_regla

CIERRE_MIN = 0.1   # s: el eje del cierre es logarítmico; un fotograma a 10 fps


def umbrales_de(persona, ventanas, cfg):
    for pliegue, en_train, en_test in rondas(ventanas):
        if ventanas.loc[en_test, "persona"].eq(persona).any():
            _, u_perclos, u_cierre = ajustar_umbrales(ventanas[en_train], cfg)
            return pliegue, u_perclos, u_cierre
    raise ValueError(f"{persona} no está en ningún pliegue")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--persona", default="p31")
    args = ap.parse_args()

    estilo.aplicar()
    cfg = leer_config()
    ventanas = caracteristicas_ventanas(cargar_features(), cfg)
    ventanas = ventanas[ventanas["clase"].isin(cfg["clases_principal"])].reset_index(drop=True)
    pliegue, u_perclos, u_cierre = umbrales_de(args.persona, ventanas, cfg)
    print(f"{args.persona}, pliegue {pliegue}: PERCLOS >= {u_perclos:.3f} o cierre >= {u_cierre:.2f} s")

    preds = pd.read_csv("results/preds_baseline.csv").query("persona == @args.persona")
    aviso = decision_suavizada(preds, 0.5, cfg["ventanas_consecutivas"])
    datos = ventanas[ventanas["persona"] == args.persona].merge(
        aviso[["clase", "ventana_ini_s", "prob_somnolencia", "aviso"]], on=["clase", "ventana_ini_s"])
    # Comprobación: la regla con estos umbrales da exactamente las predicciones guardadas.
    regla = aplicar_regla(datos, u_perclos, u_cierre)
    assert (regla == datos["prob_somnolencia"]).all(), "los umbrales no reproducen preds_baseline.csv"

    fig, ejes = plt.subplots(2, 2, figsize=(estilo.ANCHO_COLUMNA, 86 * estilo.MM), sharex=True,
                             sharey="row", layout="constrained",
                             gridspec_kw={"height_ratios": [1.15, 1]})
    for col, (clase, titulo) in enumerate([(0, "Alerta"), (10, "Somnolencia")]):
        d = datos[datos["clase"] == clase].sort_values("ventana_ini_s")
        t = (d["ventana_ini_s"] + cfg["ventana_s"]) / 60          # minuto en que acaba la ventana
        paso = cfg["paso_s"] / 60
        pct_aviso = d["aviso"].mean()
        print(f"  clase {clase}: aviso en {pct_aviso:.0%} de las ventanas")
        for fila, (columna, umbral, etiqueta) in enumerate([
                ("perclos", u_perclos, estilo.coma(u_perclos, 3)),
                ("cierre_max_s", u_cierre, f"{estilo.coma(u_cierre, 2)} s")]):
            ax = ejes[fila, col]
            for ti, a in zip(t, d["aviso"]):
                if a:
                    ax.axvspan(ti - paso / 2, ti + paso / 2, color=estilo.VERDE_AZULADO, alpha=0.22, lw=0)
            y = d[columna].clip(lower=CIERRE_MIN) if fila == 1 else d[columna]
            ax.plot(t, y, color=estilo.PIZARRA, lw=2.5, marker="o", ms=4)
            ax.axhline(umbral, color=estilo.TINTA, ls="--", lw=2)
            if col == 1:      # el valor del umbral, fuera del panel, a la derecha
                ax.text(1.02, umbral, etiqueta, transform=ax.get_yaxis_transform(), ha="left",
                        va="center", fontsize=estilo.TEXTO, fontweight="bold")
        ejes[0, col].set_title(f"{titulo} · aviso el {estilo.coma(100 * pct_aviso, 0)} %",
                               loc="center", fontsize=estilo.EJES)

    ejes[0, 0].set_ylabel("PERCLOS")
    tope = max(0.4, datos["perclos"].max() * 1.05)
    ejes[0, 0].set_ylim(0, tope)
    ejes[0, 0].yaxis.set_major_formatter(lambda v, _: estilo.coma(v, 2).rstrip("0").rstrip(","))
    ejes[1, 0].set_ylabel("Cierre (s)")
    ejes[1, 0].set_yscale("log")
    ejes[1, 0].set_ylim(CIERRE_MIN, 70)
    ejes[1, 0].set_yticks([0.1, 1, 10, 60], ["0,1", "1", "10", "60"])
    ejes[1, 0].minorticks_off()
    for ax in ejes[1]:
        ax.set_xlim(0, 11)
    fig.supxlabel("tiempo (min)", fontsize=estilo.EJES)
    # La leyenda va en el hueco del panel de alerta (su PERCLOS queda pegado a 0).
    ejes[0, 0].legend(handles=[plt.Line2D([], [], color=estilo.TINTA, ls="--", lw=2,
                                          label="umbral"),
                               Patch(color=estilo.VERDE_AZULADO, alpha=0.35, label="aviso")],
                      loc="upper center", ncol=2, fontsize=estilo.TEXTO, frameon=True, columnspacing=1.2, facecolor="white",
                      edgecolor="none", framealpha=0.75, handlelength=1.4, borderaxespad=0.1, borderpad=0.2)
    estilo.guardar(fig, f"perclos_{args.persona}")


if __name__ == "__main__":
    main()
