"""Curvas de sensibilidad frente a falsas alarmas (paso 6 de la guía).

Para cada modelo se recorren dos mandos del sistema de aviso:
  - el umbral de probabilidad (0,05 a 0,95),
  - las ventanas consecutivas positivas necesarias para avisar (1 a 5).
Cada combinación da un punto (falsas alarmas por hora, sensibilidad), calculado con
evaluar() de src/comun/metricas.py (nadie calcula métricas por su cuenta).

La rejilla de umbrales une la fija (0,05 a 0,95) con los cuantiles de las probabilidades de
cada modelo, para que cada curva recorra su rango útil (una red puede dar probabilidades
comprimidas, p. ej. todas por encima de 0,1).

La línea de cada modelo es su mejor frontera: para cada nivel de falsas alarmas, la
máxima sensibilidad que se consigue con alguna combinación de los dos mandos. El punto
grande es la configuración por defecto (umbral 0,5 y 3 ventanas seguidas).

Se EXCLUYEN de la línea los puntos degenerados: aquellos con los que, en los vídeos de
ALERTA, el espejo estaría avisando más de la mitad del tiempo (tras la decisión suavizada).
Las falsas alarmas por hora cuentan INICIOS de aviso, así que un aviso que se enciende y
ya no se apaga cuenta como "una por vídeo" (~6/h) aunque moleste todo el rato: ahí la
sensibilidad se acerca a 1 pero no dice nada del modelo. La regla solo mira vídeos de
alerta, nunca el resultado en somnolencia. Se guarda la columna pct_alerta_con_aviso.

Las curvas son DESCRIPTIVAS: muestran cuánta detección se pierde al bajar las falsas
alarmas. Se calculan sobre predicciones de test, así que no se usan para elegir un
umbral "óptimo" y presentarlo como resultado limpio.

Varias semillas: si existen results/preds_{modelo}_sN.csv (p. ej. la GRU con --semilla), se
dibuja una línea fina por semilla y el punto grande es la MEDIA entre semillas, con barras de
± una desviación en los dos ejes. No se promedian las probabilidades (no es un ensemble).

Nota: el método base devuelve 0 o 1 (no una probabilidad), así que su umbral no cambia
nada y solo varían las ventanas consecutivas (5 puntos distintos).

Escribe:
  results/curvas.csv                    todos los puntos
  results/figuras/curvas_sens_fa.png    la figura del póster

Uso (desde la raíz del repositorio, con los preds_*.csv ya generados):
    python -m src.analisis.curvas
    python -m src.analisis.curvas --modelos baseline clasico gru gru_robusto
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.comun.metricas import decision_suavizada, evaluar
from src.comun.ventanas import leer_config

NOMBRES = {"baseline": "Método base", "clasico": "Modelo clásico", "rf": "Random Forest",
           "xgb": "XGBoost", "gru": "GRU", "gru_robusto": "GRU (sin p08, p34, p41)"}
COLORES = {"baseline": "#2a78d6", "clasico": "#eb6834", "gru": "#2a9d4b",
           "rf": "#8a63d2", "xgb": "#b5832a", "gru_robusto": "#7fbf8f"}
MARCADORES = {"baseline": "o", "clasico": "s", "gru": "^", "rf": "D", "xgb": "v", "gru_robusto": "^"}
UMBRALES = np.round(np.arange(0.05, 0.951, 0.05), 2)
CONSECUTIVAS = range(1, 6)
MAX_TIEMPO_AVISO_ALERTA = 0.5  # por encima, el punto es degenerado (avisa más de la mitad del tiempo)


def umbrales_de(preds):
    """Rejilla fija + cuantiles de las probabilidades del modelo (sin los que lo dejan todo en positivo)."""
    prob = preds["prob_somnolencia"]
    cuantiles = prob.quantile(np.linspace(0.02, 0.98, 49)).round(3)
    todos = np.unique(np.concatenate([UMBRALES, cuantiles.to_numpy()]))
    return [float(u) for u in todos if u > prob.min()]


def puntos(preds, modelo, cfg):
    filas = []
    for u in umbrales_de(preds):
        for n in CONSECUTIVAS:
            cfg_n = dict(cfg, ventanas_consecutivas=n)
            m = evaluar(preds, cfg_n, umbral=u)
            suavizada = decision_suavizada(preds, u, n)
            tiempo_aviso = float(suavizada.loc[suavizada["clase"] == 0, "aviso"].mean())
            filas.append({"modelo": modelo, "umbral": u, "consecutivas": n,
                          "recall": m["recall"], "fa_por_hora": m["fa_por_hora"],
                          "pct_alerta_con_aviso": round(tiempo_aviso, 3),
                          "degenerado": tiempo_aviso > MAX_TIEMPO_AVISO_ALERTA})
    return pd.DataFrame(filas).dropna(subset=["fa_por_hora"])


def frontera(tabla):
    """Para cada nivel de falsas alarmas, la mayor sensibilidad alcanzada (de menos a más FA)."""
    t = tabla.sort_values(["fa_por_hora", "recall"], ascending=[True, False])
    mejor, filas = -1.0, []
    for _, f in t.iterrows():
        if f["recall"] > mejor:
            mejor = f["recall"]
            filas.append(f)
    return pd.DataFrame(filas)


def ficheros_de(modelo):
    """Las predicciones por semilla (preds_{modelo}_sN.csv) si existen; si no, preds_{modelo}.csv."""
    patron = re.compile(rf"preds_{re.escape(modelo)}_s(\d+)\.csv")
    por_semilla = sorted((int(m.group(1)), f) for f in Path("results").glob(f"preds_{modelo}_s*.csv")
                         if (m := patron.fullmatch(f.name)))
    if por_semilla:
        return por_semilla
    ruta = Path("results") / f"preds_{modelo}.csv"
    return [(None, ruta)] if ruta.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--modelos", nargs="*", default=["baseline", "clasico", "gru"])
    args = ap.parse_args()

    cfg = leer_config()
    Path("results/figuras").mkdir(parents=True, exist_ok=True)
    todos = []

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    for modelo in args.modelos:
        ficheros = ficheros_de(modelo)
        if not ficheros:
            print(f"Aviso: no encuentro predicciones de {modelo}; me lo salto")
            continue
        color = COLORES.get(modelo, "gray")
        marcador = MARCADORES.get(modelo, "o")
        etiqueta = NOMBRES.get(modelo, modelo)
        varias = len(ficheros) > 1
        if varias:
            etiqueta += f" ({len(ficheros)} semillas)"

        defecto = []
        for i, (semilla, ruta) in enumerate(ficheros):
            preds = pd.read_csv(ruta)
            tabla = puntos(preds, modelo, cfg).assign(semilla=semilla)
            todos.append(tabla)
            validos = tabla[~tabla["degenerado"]]
            f = frontera(validos)
            if varias:
                ax.plot(f["fa_por_hora"], f["recall"], color=color, lw=1, alpha=0.5,
                        label=etiqueta if i == 0 else None)
            else:
                ax.scatter(validos["fa_por_hora"], validos["recall"], s=10, color=color, alpha=0.18,
                           linewidths=0)
                ax.plot(f["fa_por_hora"], f["recall"], color=color, lw=2, marker=marcador, ms=4,
                        label=etiqueta)
            defecto.append(evaluar(preds, cfg))  # configuración por defecto: umbral 0,5 y 3 seguidas

        d = pd.DataFrame(defecto)[["fa_por_hora", "recall"]]
        fa, rec = d["fa_por_hora"].mean(), d["recall"].mean()
        if varias:
            ax.errorbar([fa], [rec], xerr=[d["fa_por_hora"].std()], yerr=[d["recall"].std()],
                        color="black", lw=1, capsize=3, zorder=4)
        ax.scatter([fa], [rec], s=120, color=color, marker=marcador,
                   edgecolors="black", linewidths=1.5, zorder=5)
        extra = (f" (± {d['fa_por_hora'].std():.2f} y ± {d['recall'].std():.2f} entre semillas)"
                 if varias else "")
        print(f"{etiqueta:26} por defecto: {fa:5.2f} falsas alarmas/h, sensibilidad {rec:.2f}{extra}")

    if not todos:
        raise SystemExit("No hay ningún preds_*.csv; ejecuta antes los modelos")

    ax.set_xlabel("Falsas alarmas por hora (en vídeos de alerta)")
    ax.set_ylabel("Sensibilidad (somnolencia detectada)")
    ax.set_title("Cuánta detección se pierde al bajar las falsas alarmas")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", title="Línea = mejor frontera\nPunto grande = umbral 0,5 y 3 ventanas\n"
                                       "(media ± desv. si hay varias semillas)")
    fig.tight_layout()
    fig.savefig("results/figuras/curvas_sens_fa.png")

    pd.concat(todos, ignore_index=True).to_csv("results/curvas.csv", index=False)
    print("\nGuardado results/curvas.csv y results/figuras/curvas_sens_fa.png")


if __name__ == "__main__":
    main()
