"""La GRU con varias semillas: media y desviación, y su análisis de robustez.

Una sola ejecución de la GRU no es fiable: con la misma semilla y los mismos datos, el F1
cambia de un ordenador a otro. Por eso se entrena con varias semillas y se informa la
media ± desviación ENTRE SEMILLAS (no un ensemble: cada semilla es una GRU independiente).

Robustez: para cada semilla se compara la GRU entrenada CON y SIN p08, p34 y p41, evaluando
las dos sobre las MISMAS personas de test (las 22 restantes), igual que robustez.py.

Necesita, para cada semilla N:
    python -m src.modelos.gru --semilla N
    python -m src.modelos.gru --semilla N --excluir p08 p34 p41

Escribe:
  results/gru_semillas.csv   una fila por semilla (todas las personas y robustez)
  results/gru_resumen.csv    media y desviación entre semillas

Uso (desde la raíz del repositorio):
    python -m src.analisis.semillas
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from src.comun.metricas import evaluar_por_pliegue
from src.comun.ventanas import leer_config

METRICAS = ["f1", "precision", "recall", "fa_por_hora", "latencia_s"]


def semillas_disponibles(carpeta="results"):
    """Semillas N con preds_gru_sN.csv."""
    return sorted(int(m.group(1)) for f in Path(carpeta).glob("preds_gru_s*.csv")
                  if (m := re.fullmatch(r"preds_gru_s(\d+)\.csv", f.name)))


def medias(preds, cfg):
    tabla = evaluar_por_pliegue(preds, cfg)
    return {m: float(tabla.loc["media", m]) for m in METRICAS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--excluidas", nargs="*", default=["p08", "p34", "p41"])
    args = ap.parse_args()

    cfg = leer_config()
    semillas = semillas_disponibles()
    if not semillas:
        raise SystemExit("No hay results/preds_gru_sN.csv; entrena antes con --semilla N")

    filas = []
    for n in semillas:
        todas = pd.read_csv(f"results/preds_gru_s{n}.csv")
        fila = {"semilla": n, **{m: round(v, 3) for m, v in medias(todas, cfg).items()}}

        ruta_rob = Path(f"results/preds_gru_robusto_s{n}.csv")
        if ruta_rob.exists():
            con = todas[~todas["persona"].isin(args.excluidas)]
            sin = pd.read_csv(ruta_rob)
            sin = sin[~sin["persona"].isin(args.excluidas)]
            if set(con["persona"]) != set(sin["persona"]):
                raise SystemExit(f"Semilla {n}: las dos versiones no tienen las mismas personas de test")
            f1_con, f1_sin = medias(con, cfg)["f1"], medias(sin, cfg)["f1"]
            fila.update({"f1_con_22": round(f1_con, 3), "f1_sin_22": round(f1_sin, 3),
                         "dif_sin_menos_con": round(f1_sin - f1_con, 3)})
        else:
            print(f"Aviso: falta {ruta_rob}; la semilla {n} no entra en la robustez")
        filas.append(fila)

    tabla = pd.DataFrame(filas)
    numericas = tabla.drop(columns="semilla")
    resumen = pd.DataFrame({"media": numericas.mean(), "desv": numericas.std(),
                            "min": numericas.min(), "max": numericas.max()}).round(3)

    Path("results").mkdir(exist_ok=True)
    tabla.to_csv("results/gru_semillas.csv", index=False)
    resumen.to_csv("results/gru_resumen.csv", index_label="metrica")

    print(f"GRU con {len(semillas)} semillas: {', '.join(map(str, semillas))}\n")
    print(tabla.to_string(index=False))
    print("\nResumen entre semillas:")
    print(resumen.to_string())
    if "dif_sin_menos_con" in tabla:
        d = tabla["dif_sin_menos_con"].dropna()
        print(f"\nRobustez: F1 sin - con = {d.mean():+.3f} ± {d.std():.3f} "
              f"({(d > 0).sum()} de {len(d)} semillas mejoran sin esas personas)")
    print("\nGuardado en results/gru_semillas.csv y results/gru_resumen.csv")


if __name__ == "__main__":
    main()
