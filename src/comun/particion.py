"""Pliegues por persona (contrato C3): qué ventanas son de entrenamiento y cuáles de test.

Todos los modelos (baseline, clásico y GRU) usan estas funciones, así comparan
exactamente las mismas rondas. Solo se usan los pliegues que tengan datos: con
2 pliegues hay 2 rondas, con 5 pliegues hay 5, sin cambiar nada.
"""
import json


def cargar_pliegues(ruta="splits/folds.json"):
    """Devuelve {pliegue: [personas]} con los pliegues no vacíos."""
    with open(ruta) as f:
        pliegues = json.load(f)
    return {int(k): v for k, v in pliegues.items() if v}


def rondas(tabla, ruta="splits/folds.json"):
    """Genera (pliegue_test, mascara_train, mascara_test) para cada ronda.

    'tabla' es cualquier tabla con una columna 'persona' (ventanas o metadatos de la GRU).
    Una persona nunca está a la vez en train y en test.
    """
    pliegues = cargar_pliegues(ruta)
    con_datos = {k: v for k, v in pliegues.items() if tabla["persona"].isin(v).any()}
    if len(con_datos) < 2:
        raise ValueError("Hacen falta al menos 2 pliegues con datos para evaluar")
    for pliegue_test, personas_test in sorted(con_datos.items()):
        test = tabla["persona"].isin(personas_test)
        train = tabla["persona"].isin(
            [p for k, ps in con_datos.items() if k != pliegue_test for p in ps])
        yield pliegue_test, train.to_numpy(), test.to_numpy()