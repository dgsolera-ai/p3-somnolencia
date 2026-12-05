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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--modelos", nargs="*", default=["baseline", "clasico", "gru"])
    args = ap.parse_args()

    cfg = leer_config()
    Path("results/figuras").mkdir(parents=True, exist_ok=True)
    todos = []

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    for modelo in args.modelos:
        ruta = Path("results") / f"preds_{modelo}.csv"
        if not ruta.exists():
            print(f"Aviso: no encuentro {ruta}; me lo salto")
            continue
        preds = pd.read_csv(ruta)
        tabla = puntos(preds, modelo, cfg)
        todos.append(tabla)
        color = COLORES.get(modelo, "gray")
        marcador = MARCADORES.get(modelo, "o")
        etiqueta = NOMBRES.get(modelo, modelo)

        validos = tabla[~tabla["degenerado"]]
        ax.scatter(validos["fa_por_hora"], validos["recall"], s=10, color=color, alpha=0.18, linewidths=0)
        f = frontera(validos)
        ax.plot(f["fa_por_hora"], f["recall"], color=color, lw=2, marker=marcador, ms=4, label=etiqueta)

        d = evaluar(preds, cfg)  # configuración por defecto: umbral 0,5 y 3 seguidas
        ax.scatter([d["fa_por_hora"]], [d["recall"]], s=120, color=color, marker=marcador,
                   edgecolors="black", linewidths=1.5, zorder=5)
        print(f"{etiqueta:26} por defecto: {d['fa_por_hora']:5.2f} falsas alarmas/h, sensibilidad {d['recall']:.2f}")

    if not todos:
        raise SystemExit("No hay ningún preds_*.csv; ejecuta antes los modelos")

    ax.set_xlabel("Falsas alarmas por hora (en vídeos de alerta)")
    ax.set_ylabel("Sensibilidad (somnolencia detectada)")
    ax.set_title("Cuánta detección se pierde al bajar las falsas alarmas")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", title="Línea = mejor frontera\nPunto grande = umbral 0,5 y 3 ventanas")
    fig.tight_layout()
    fig.savefig("results/figuras/curvas_sens_fa.png")

    pd.concat(todos, ignore_index=True).to_csv("results/curvas.csv", index=False)
    print("\nGuardado results/curvas.csv y results/figuras/curvas_sens_fa.png")


if __name__ == "__main__":
    main()
