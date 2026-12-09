"""Modelo clásico: Random Forest y XGBoost sobre las características de cada ventana.

Para cada pliegue de test:
  1. Con las personas de entrenamiento, una validación cruzada INTERNA (también por
     persona) decide si Random Forest o XGBoost es mejor. El pliegue de test no se mira.
  2. El modelo elegido se reentrena con todo el entrenamiento y predice el test.

Escribe:
  results/preds_clasico.csv   el modelo elegido en cada ronda (es el que se compara)
  results/preds_rf.csv        Random Forest en todas las rondas (para el póster)
  results/preds_xgb.csv       XGBoost en todas las rondas (para el póster)
  results/importancia_clasico.csv   qué características pesan más

Con --excluir (análisis de robustez) solo escribe results/preds_clasico_robusto.csv.

Uso (desde la raíz del repositorio):
    python -m src.modelos.clasico
    python -m src.modelos.clasico --excluir p08 p34 p41
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from src.comun.metricas import evaluar_por_pliegue, guardar_preds
from src.comun.particion import rondas
from src.comun.ventanas import caracteristicas_ventanas, cargar_features, leer_config

META = ["persona", "pliegue", "clase", "ventana_ini_s"]


def crear_modelo(nombre, y_train, semilla):
    if nombre == "rf":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=semilla, n_jobs=-1)
    peso = (y_train == 0).sum() / max((y_train == 1).sum(), 1)  # compensa el desequilibrio
    return XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="logloss",
        random_state=semilla, n_jobs=-1)


def f1_interno(nombre, X, y, personas, semilla):
    """F1 medio de una validación cruzada por persona DENTRO del entrenamiento."""
    k = min(4, personas.nunique())
    notas = []
    for tr, va in GroupKFold(n_splits=k).split(X, y, groups=personas):
        modelo = crear_modelo(nombre, y.iloc[tr], semilla).fit(X.iloc[tr], y.iloc[tr])
        notas.append(f1_score(y.iloc[va], modelo.predict(X.iloc[va]), zero_division=0))
    return float(np.mean(notas))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--excluir", nargs="*", default=[], help="personas a quitar (análisis de robustez)")
    args = ap.parse_args()

    cfg = leer_config()
    semilla = cfg["semilla"]
    ventanas = caracteristicas_ventanas(cargar_features(), cfg)
    ventanas = ventanas[ventanas["clase"].isin(cfg["clases_principal"])]
    if args.excluir:
        ventanas = ventanas[~ventanas["persona"].isin(args.excluir)]
        print(f"Excluidas: {', '.join(args.excluir)}")
    ventanas = ventanas.reset_index(drop=True)
    columnas = [c for c in ventanas.columns if c not in META]
    y_todas = (ventanas["clase"] == 10).astype(int)

    preds = {"rf": [], "xgb": [], "clasico": []}
    importancias = []
    for pliegue, en_train, en_test in rondas(ventanas):
        train, test = ventanas[en_train], ventanas[en_test]
        medianas = train[columnas].median()  # huecos (ventanas sin cara) con la mediana de train
        X_train, X_test = train[columnas].fillna(medianas), test[columnas].fillna(medianas)
        y_train = y_todas[en_train]

        notas = {m: f1_interno(m, X_train, y_train, train["persona"], semilla) for m in ("rf", "xgb")}
        elegido = max(notas, key=notas.get)
        print(f"Pliegue {pliegue} de test: F1 interno RF = {notas['rf']:.3f}, "
              f"XGB = {notas['xgb']:.3f} -> elijo {elegido.upper()}")

        for nombre in ("rf", "xgb"):
            modelo = crear_modelo(nombre, y_train, semilla).fit(X_train, y_train)
            salida = test[META].copy()
            salida["prob_somnolencia"] = modelo.predict_proba(X_test)[:, 1]
            preds[nombre].append(salida)
            if nombre == elegido:
                preds["clasico"].append(salida)
            if nombre == "rf":
                importancias.append(pd.Series(modelo.feature_importances_, index=columnas))

    if args.excluir:
        robusto = pd.concat(preds["clasico"], ignore_index=True)
        print(f"\nPredicciones guardadas en {guardar_preds(robusto, 'clasico_robusto')}\n")
        print(evaluar_por_pliegue(robusto, cfg).to_string())
        return

    for nombre, partes in preds.items():
        guardar_preds(pd.concat(partes, ignore_index=True), nombre)

    importancia = pd.concat(importancias, axis=1).mean(axis=1).sort_values(ascending=False)
    importancia.rename("importancia").to_csv("results/importancia_clasico.csv")

    todas = {n: pd.concat(p, ignore_index=True) for n, p in preds.items()}
    print("\nModelo clásico (elegido por validación interna):")
    print(evaluar_por_pliegue(todas["clasico"], cfg).to_string())
    for nombre in ("rf", "xgb"):
        print(f"\nSolo {nombre.upper()} (comparación):")
        print(evaluar_por_pliegue(todas[nombre], cfg).loc[["media", "desv"]].to_string())
    print("\nCaracterísticas más importantes (Random Forest):")
    print(importancia.head(8).round(3).to_string())


if __name__ == "__main__":
    main()