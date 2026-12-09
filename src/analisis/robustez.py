"""Análisis de robustez: ¿cambian los resultados sin las personas con cambio de cámara?

p08, p34 y p41 grabaron la alerta y la somnolencia con resoluciones distintas, así que un
modelo podría aprender la cámara en vez de la somnolencia. Para comprobarlo se compara cada
modelo entrenado CON ellas y SIN ellas, evaluando los dos SOBRE LAS MISMAS PERSONAS DE TEST
(las 22 restantes). Si se evaluaran sobre personas distintas, la diferencia podría deberse
a quién se evalúa y no a con quién se entrena.

Necesita las predicciones normales y las de robustez:
    python -m src.modelos.baseline --excluir p08 p34 p41
    python -m src.modelos.clasico  --excluir p08 p34 p41
    python -m src.modelos.gru      --excluir p08 p34 p41

Escribe results/robustez.csv.

Uso (desde la raíz del repositorio):
    python -m src.analisis.robustez
"""
import argparse
from pathlib import Path

import pandas as pd

from src.comun.metricas import evaluar_por_pliegue
from src.comun.ventanas import leer_config

NOMBRES = {"baseline": "Método base", "clasico": "Modelo clásico", "gru": "GRU"}
METRICAS = ["f1", "recall", "precision", "fa_por_hora"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--excluidas", nargs="*", default=["p08", "p34", "p41"])
    args = ap.parse_args()

    cfg = leer_config()
    filas = []
    for modelo, nombre in NOMBRES.items():
        rutas = {"con": Path(f"results/preds_{modelo}.csv"),
                 "sin": Path(f"results/preds_{modelo}_robusto.csv")}
        if not all(r.exists() for r in rutas.values()):
            print(f"Aviso: faltan predicciones de {nombre}; me lo salto")
            continue
        preds = {k: pd.read_csv(r) for k, r in rutas.items()}

        # Mismo test para las dos versiones: solo las personas que no se excluyeron.
        preds = {k: p[~p["persona"].isin(args.excluidas)] for k, p in preds.items()}
        if set(preds["con"]["persona"]) != set(preds["sin"]["persona"]):
            raise SystemExit(f"{nombre}: las dos versiones no tienen las mismas personas de test")

        for version, p in preds.items():
            media = evaluar_por_pliegue(p, cfg).loc["media"]
            filas.append({"modelo": nombre, "entrenado": f"{version} {', '.join(args.excluidas)}",
                          "personas_test": p["persona"].nunique(),
                          **{m: round(float(media[m]), 3) for m in METRICAS}})

    if not filas:
        raise SystemExit("No hay predicciones de robustez; ejecuta antes los modelos con --excluir")
    tabla = pd.DataFrame(filas)
    Path("results").mkdir(exist_ok=True)
    tabla.to_csv("results/robustez.csv", index=False)

    print(tabla.to_string(index=False))
    print("\nDiferencia (sin - con) en F1 sobre el mismo test:")
    for nombre, g in tabla.groupby("modelo", sort=False):
        print(f"  {nombre:15} {g['f1'].iloc[1] - g['f1'].iloc[0]:+.3f}")
    print("\nGuardado en results/robustez.csv")


if __name__ == "__main__":
    main()
