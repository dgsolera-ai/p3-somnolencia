"""Calcula los umbrales del método base con TODAS las personas, para usarlos en la demo.

En la evaluación (baseline.py) los umbrales se ajustan solo con el entrenamiento de cada
ronda y buscan el mejor F1. Para la demo no hay test: se ajustan con las 25 personas y se
guardan en demo/umbrales.json (números sueltos, sin datos personales). Las cifras que se
muestran aquí son OPTIMISTAS, porque se miden con los mismos datos con los que se ajusta;
las del póster son las de baseline.py y las curvas.

Dos modos:
  - por defecto: el mejor F1 (igual que baseline.py). Suele molestar mucho a una persona alerta.
  - --max-fa X: la mayor sensibilidad con como mucho X falsas alarmas por hora. Es lo que
    importa en un espejo doméstico. Se puede combinar con --seguidas N (ventanas positivas
    seguidas para preguntar, solo en la demo).

Uso (desde la raíz del repositorio, con features/ completo):
    python -m demo.ajustar_umbrales
    python -m demo.ajustar_umbrales --max-fa 4 --seguidas 3
"""
import argparse
import itertools
import json

import numpy as np

from demo.motor import RUTA_UMBRALES
from src.comun.metricas import evaluar
from src.comun.ventanas import caracteristicas_ventanas, cargar_features, leer_config
from src.modelos.baseline import aplicar_regla


def candidatos(ventanas):
    c1 = np.unique(np.percentile(ventanas["perclos"], np.arange(5, 100, 5)))
    c2 = np.unique(np.percentile(ventanas["cierre_max_s"], np.arange(5, 100, 5)))
    return c1, c2


def buscar(ventanas, cfg, max_fa=None):
    """Devuelve (metricas, u_perclos, u_cierre). Sin max_fa: mejor F1. Con max_fa: mejor sensibilidad."""
    c1, c2 = candidatos(ventanas)
    mejor, minimo = None, None
    for u1, u2 in itertools.product(c1, c2):
        m = evaluar(ventanas.assign(prob_somnolencia=aplicar_regla(ventanas, u1, u2)), cfg)
        if minimo is None or m["fa_por_hora"] < minimo:
            minimo = m["fa_por_hora"]
        if max_fa is None:
            clave = (m["f1"], -m["fa_por_hora"])
        elif m["fa_por_hora"] <= max_fa:
            clave = (m["recall"], m["f1"])
        else:
            continue
        if mejor is None or clave > mejor[0]:
            mejor = (clave, m, float(u1), float(u2))
    if mejor is None:
        raise SystemExit(f"Ninguna combinación llega a {max_fa} falsas alarmas/h "
                         f"(la mínima es {minimo:.1f}). Prueba con --max-fa mayor o --seguidas mayor.")
    return mejor[1], mejor[2], mejor[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--max-fa", type=float, help="falsas alarmas por hora máximas (en vídeos de alerta)")
    ap.add_argument("--seguidas", type=int, help="ventanas positivas seguidas (por defecto, config.yaml)")
    args = ap.parse_args()

    cfg = leer_config()
    seguidas = args.seguidas or cfg["ventanas_consecutivas"]
    cfg = dict(cfg, ventanas_consecutivas=seguidas)
    ventanas = caracteristicas_ventanas(cargar_features(), cfg)
    ventanas = ventanas[ventanas["clase"].isin(cfg["clases_principal"])].reset_index(drop=True)

    m, perclos, cierre = buscar(ventanas, cfg, args.max_fa)
    datos = {
        "perclos": round(perclos, 4),
        "cierre_max_s": round(cierre, 3),
        "seguidas": int(seguidas),
        "criterio": "mejor F1" if args.max_fa is None else f"mejor sensibilidad con <= {args.max_fa} falsas alarmas/h",
        "personas": int(ventanas["persona"].nunique()),
        "en_ajuste": {k: round(float(m[k]), 3) for k in ("f1", "recall", "fa_por_hora")},
        "nota": "Ajustado con todas las personas: las cifras son optimistas (ver results/ para la evaluación real).",
    }
    with open(RUTA_UMBRALES, "w") as f:
        json.dump(datos, f, indent=1, ensure_ascii=False)
    print(json.dumps(datos, indent=1, ensure_ascii=False))
    print(f"\nGuardado en {RUTA_UMBRALES}")


if __name__ == "__main__":
    main()
