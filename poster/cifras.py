"""Todas las cifras del póster, calculadas desde results/ y features/ (ninguna a mano).

La plantilla del póster (poster/plantilla.html) solo lleva marcadores $nombre; este módulo
les da valor. Así cada número del PDF tiene un origen que se puede volver a calcular.

Uso (desde la raíz del repositorio):
    python -m poster.cifras          # imprime cada cifra con su valor
"""
from pathlib import Path

import numpy as np
import pandas as pd

from poster.estilo import coma
from src.comun.metricas import decision_suavizada, evaluar_por_pliegue
from src.comun.particion import cargar_pliegues
from src.comun.ventanas import leer_config


def _con_signo(x, decimales=2):
    texto = coma(abs(x), decimales)
    return ("+" if round(x, decimales) >= 0 else "−") + texto


def cifras():
    cfg = leer_config()
    c = {"consecutivas": str(cfg["ventanas_consecutivas"])}

    # Datos
    pliegues = cargar_pliegues()
    c["n_personas"] = str(sum(len(v) for v in pliegues.values()))
    c["n_por_pliegue"] = str(len(next(iter(pliegues.values()))))
    videos = sorted(Path("features").glob("p*_c*.csv"))
    c["n_videos"] = str(len(videos))
    cara = min(pd.read_csv(f, usecols=["cara_ok"])["cara_ok"].mean() for f in videos)
    c["pct_cara_min"] = coma(np.floor(100 * cara), 0)          # p. ej. 99,4 % -> "más del 99 %"

    # Tabla principal: media de los 5 pliegues (y desviación del F1 entre pliegues)
    for modelo in ["baseline", "clasico"]:
        t = evaluar_por_pliegue(pd.read_csv(f"results/preds_{modelo}.csv"), cfg)
        m, d = t.loc["media"], t.loc["desv"]
        c[f"{modelo}_f1"] = coma(m["f1"])
        c[f"{modelo}_f1_desv"] = coma(d["f1"])
        c[f"{modelo}_prec"] = coma(m["precision"])
        c[f"{modelo}_sens"] = coma(m["recall"])
        c[f"{modelo}_fa"] = coma(m["fa_por_hora"], 1)
        c[f"{modelo}_lat"] = coma(m["latencia_s"], 0)
    gru = pd.read_csv("results/gru_resumen.csv").set_index("metrica")
    c["gru_f1"] = coma(gru.loc["f1", "media"])
    c["gru_f1_desv"] = coma(gru.loc["f1", "desv"])
    c["gru_prec"] = coma(gru.loc["precision", "media"])
    c["gru_sens"] = coma(gru.loc["recall", "media"])
    c["gru_fa"] = coma(gru.loc["fa_por_hora", "media"], 1)
    c["gru_lat"] = coma(gru.loc["latencia_s", "media"], 0)
    c["gru_f1_min"] = coma(gru.loc["f1", "min"])
    c["gru_f1_max"] = coma(gru.loc["f1", "max"])
    c["n_semillas"] = str(len(pd.read_csv("results/gru_semillas.csv")))

    # Ventanas de entrenamiento por ronda (media de las 5 rondas)
    preds = pd.read_csv("results/preds_baseline.csv")
    por_pliegue = preds.groupby("pliegue").size()
    entrenamiento = (len(preds) - por_pliegue).mean()
    c["ventanas_train"] = f"{int(round(entrenamiento, -2)):,}".replace(",", ".")

    # Matriz de confusión y tiempo con aviso en los vídeos de alerta (método base)
    sv = decision_suavizada(preds, 0.5, cfg["ventanas_consecutivas"])
    n_somn = sv.loc[sv["clase"] == 10, "persona"].nunique()
    c["fn_estructurales"] = str((cfg["ventanas_consecutivas"] - 1) * n_somn)
    # Todas las ventanas de alerta juntas (= FP / (VN + FP) de la matriz de la Fig. 3).
    alerta = sv.loc[sv["clase"] == 0, "aviso"]
    c["pct_aviso_alerta"] = coma(100 * alerta.mean(), 0)

    # Robustez (mismo test de 22 personas)
    r = pd.read_csv("results/robustez.csv").set_index(["modelo", "entrenado"])["f1"]
    con, sin = "con p08, p34, p41", "sin p08, p34, p41"
    c["rob_base"] = _con_signo(r[("Método base", sin)] - r[("Método base", con)])
    c["rob_clasico"] = _con_signo(r[("Modelo clásico", sin)] - r[("Modelo clásico", con)])
    c["rob_gru"] = _con_signo(gru.loc["dif_sin_menos_con", "media"])
    c["rob_gru_desv"] = coma(gru.loc["dif_sin_menos_con", "desv"])
    c["rob_personas"] = str(int(pd.read_csv("results/robustez.csv")["personas_test"].iloc[0]))

    # Curvas: mejor sensibilidad por debajo de 4 falsas alarmas por hora
    cur = pd.read_csv("results/curvas.csv")
    cur = cur[~cur["degenerado"] & (cur["fa_por_hora"] < 4)]
    c["curva_clasico_4"] = coma(cur.loc[cur["modelo"] == "clasico", "recall"].max())
    gru4 = cur[cur["modelo"] == "gru"].groupby("semilla")["recall"].max()
    c["curva_gru_4_min"], c["curva_gru_4_max"] = coma(gru4.min()), coma(gru4.max())

    # Somnolencia evidente frente a sutil
    pp = pd.read_csv("results/por_persona.csv")
    medias = pp.groupby("tipo")[["f1_baseline", "f1_clasico"]].mean()
    for modelo in ["baseline", "clasico"]:
        for tipo in ["evidente", "sutil"]:
            c[f"{modelo}_f1_{tipo}"] = coma(medias.loc[tipo, f"f1_{modelo}"])
    c["n_evidente"] = str((pp["tipo"] == "evidente").sum())
    c["n_sutil"] = str((pp["tipo"] == "sutil").sum())

    # Ejemplo de la Fig. 2 (p33) y caso de p31
    for persona in ["p33", "p31"]:
        a = sv[sv["persona"] == persona].groupby("clase")["aviso"].mean()
        c[f"{persona}_aviso_alerta"] = coma(100 * a[0], 0)
        c[f"{persona}_aviso_somn"] = coma(100 * a[10], 0)

    # Características más importantes (Random Forest)
    imp = pd.read_csv("results/importancia_clasico.csv", index_col=0)["importancia"]
    c["imp_pitch_puesto"] = str(list(imp.index).index("pitch_max") + 1)
    c["n_caracteristicas"] = str(len(imp))
    return c


if __name__ == "__main__":
    for nombre, valor in cifras().items():
        print(f"{nombre:22} {valor}")
