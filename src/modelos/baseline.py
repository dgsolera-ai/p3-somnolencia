"""Método base: umbrales fijos sobre PERCLOS y cierre máximo.

Regla: somnolencia si PERCLOS >= u1 O cierre máximo >= u2.
Los dos umbrales se eligen SOLO con los pliegues de entrenamiento (búsqueda en rejilla
maximizando el F1) y se aplican al pliegue de test.

Uso (desde la raíz del repositorio):
    python -m src.modelos.baseline
    python -m src.modelos.baseline --excluir p08 p34 p41   # análisis de robustez
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from src.comun.metricas import evaluar, evaluar_por_pliegue, guardar_preds
from src.comun.particion import rondas
from src.comun.ventanas import caracteristicas_ventanas, cargar_features, leer_config


def aplicar_regla(tabla, u_perclos, u_cierre):
    return ((tabla["perclos"] >= u_perclos) | (tabla["cierre_max_s"] >= u_cierre)).astype(float)


def ajustar_umbrales(train, cfg):
    """Prueba combinaciones de umbrales (percentiles de train) y se queda con la de mejor F1."""
    cand_perclos = np.unique(np.percentile(train["perclos"], np.arange(5, 100, 5)))
    cand_cierre = np.unique(np.percentile(train["cierre_max_s"], np.arange(5, 100, 5)))
    mejor = (-1.0, None, None)
    for u1, u2 in itertools.product(cand_perclos, cand_cierre):
        prueba = train.assign(prob_somnolencia=aplicar_regla(train, u1, u2))
        f1 = evaluar(prueba, cfg)["f1"]
        if f1 > mejor[0]:
            mejor = (f1, u1, u2)
    return mejor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--excluir", nargs="*", default=[], help="personas a quitar (análisis de robustez)")
    args = ap.parse_args()

    cfg = leer_config()
    ventanas = caracteristicas_ventanas(cargar_features(), cfg)
    ventanas = ventanas[ventanas["clase"].isin(cfg["clases_principal"])]
    if args.excluir:
        ventanas = ventanas[~ventanas["persona"].isin(args.excluir)]
        print(f"Excluidas: {', '.join(args.excluir)}")
    ventanas = ventanas.reset_index(drop=True)

    partes = []
    for pliegue, en_train, en_test in rondas(ventanas):
        train, test = ventanas[en_train], ventanas[en_test].copy()
        f1_train, u1, u2 = ajustar_umbrales(train, cfg)
        print(f"Pliegue {pliegue} de test: PERCLOS >= {u1:.3f} o cierre >= {u2:.2f} s "
              f"(F1 en train = {f1_train:.3f})")
        test["prob_somnolencia"] = aplicar_regla(test, u1, u2)
        partes.append(test)

    preds = pd.concat(partes, ignore_index=True)
    ruta = guardar_preds(preds, "baseline_robusto" if args.excluir else "baseline")
    print(f"\nPredicciones guardadas en {ruta}\n")
    print(evaluar_por_pliegue(preds, cfg).to_string())


if __name__ == "__main__":
    main()