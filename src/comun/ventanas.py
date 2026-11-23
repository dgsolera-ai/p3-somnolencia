"""Ventanas temporales a partir de los CSV de indicadores (contrato C2).

Lo usan los modelos de la Persona A (características por ventana) y la GRU
de la Persona B (secuencias por ventana). Una sola implementación para los dos.

Prueba rápida (desde la raíz del repositorio):
    python -m src.comun.ventanas
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CANALES_SECUENCIA = ["ear_izq", "ear_der", "mar", "pitch", "yaw", "roll", "cara_ok"]

# Umbrales de los eventos (sobre valores ya calibrados). Se documentan en el póster.
UMBRAL_OJO_CERRADO = 0.6   # EAR relativo: ojo cerrado si baja del 60 % de su nivel normal
CIERRE_LARGO_S = 1.0       # un cierre de 1 s o más ya no es un parpadeo normal
UMBRAL_BOSTEZO = 0.5       # MAR absoluto: boca muy abierta
BOSTEZO_MIN_S = 1.0        # hablar abre la boca a ratos; bostezar la mantiene abierta


def leer_config(ruta="config.yaml"):
    defecto = {"fps_muestreo": 10, "calibracion_s": 30, "ventana_s": 60, "paso_s": 15,
               "ventanas_consecutivas": 3, "clases_principal": [0, 10], "semilla": 42}
    try:
        with open(ruta) as f:
            return {**defecto, **yaml.safe_load(f)}
    except FileNotFoundError:
        print(f"Aviso: no encuentro {ruta}; uso los valores por defecto de la guía")
        return defecto


def cargar_features(carpeta="features", personas=None):
    """Junta todos los CSV de indicadores en una sola tabla."""
    tablas = [pd.read_csv(f) for f in sorted(Path(carpeta).glob("p*_c*.csv"))]
    df = pd.concat(tablas, ignore_index=True)
    if personas is not None:
        df = df[df["persona"].isin(personas)]
    return df


def calibrar(video, calibracion_s):
    """Normaliza un vídeo con sus primeros segundos.

    - EAR: se divide por su mediana inicial (cada persona tiene ojos de distinto tamaño).
    - Pitch: se le resta su mediana inicial (cada cámara está a una altura distinta).
    - MAR: NO se toca. Con la boca cerrada vale casi 0, y dividir por casi 0 dispara el valor.
    """
    v = video.copy()
    v["ear"] = v[["ear_izq", "ear_der"]].mean(axis=1)
    inicio = v[(v["t_s"] < calibracion_s) & (v["cara_ok"] == 1)]
    ear_ref = inicio["ear"].median()
    pitch_ref = inicio["pitch"].median()
    v["ear_rel"] = v["ear"] / ear_ref
    v["ear_izq_rel"] = v["ear_izq"] / ear_ref
    v["ear_der_rel"] = v["ear_der"] / ear_ref
    v["pitch_rel"] = v["pitch"] - pitch_ref
    return v


def _rachas(mascara):
    """Longitudes de los tramos seguidos de True. [F,T,T,F,T] -> [2, 1]."""
    m = np.asarray(mascara, dtype=int)
    bordes = np.diff(np.concatenate([[0], m, [0]]))
    return np.flatnonzero(bordes == -1) - np.flatnonzero(bordes == 1)


def _caracteristicas(w, fps):
    """Características de una ventana ya calibrada."""
    validos = w[w["cara_ok"] == 1]
    minutos = len(w) / fps / 60
    if validos.empty:
        return {"pct_cara": 0.0}

    cerrado = validos["ear_rel"] < UMBRAL_OJO_CERRADO
    cierres_s = _rachas(cerrado) / fps
    bostezos_s = _rachas(validos["mar"] > UMBRAL_BOSTEZO) / fps
    return {
        "ear_medio": validos["ear"].mean(),
        "ear_rel_medio": validos["ear_rel"].mean(),
        "ear_rel_std": validos["ear_rel"].std(),
        "perclos": cerrado.mean(),
        "parpadeos_min": (cierres_s < CIERRE_LARGO_S).sum() / minutos,
        "cierre_medio_s": cierres_s.mean() if len(cierres_s) else 0.0,
        "cierre_max_s": cierres_s.max() if len(cierres_s) else 0.0,
        "cierres_largos": int((cierres_s >= CIERRE_LARGO_S).sum()),
        "bostezos": int((bostezos_s >= BOSTEZO_MIN_S).sum()),
        "mar_max": validos["mar"].max(),
        "pitch_medio": validos["pitch_rel"].mean(),
        "pitch_std": validos["pitch_rel"].std(),
        "pitch_max": validos["pitch_rel"].max(),
        "pct_cara": len(validos) / len(w),
    }


def _ventanas_de_un_video(video, cfg):
    """Genera (inicio, tramo de la tabla) para cada ventana completa del vídeo."""
    duracion = video["t_s"].max()
    ini = 0.0
    while ini + cfg["ventana_s"] <= duracion:
        tramo = video[(video["t_s"] >= ini) & (video["t_s"] < ini + cfg["ventana_s"])]
        yield ini, tramo
        ini += cfg["paso_s"]


def caracteristicas_ventanas(df, cfg=None):
    """Una fila por ventana: persona, pliegue, clase, ventana_ini_s + características. (Persona A)"""
    cfg = cfg or leer_config()
    filas = []
    for (persona, clase), video in df.groupby(["persona", "clase"]):
        video = calibrar(video.sort_values("t_s"), cfg["calibracion_s"])
        for ini, tramo in _ventanas_de_un_video(video, cfg):
            filas.append({
                "persona": persona,
                "pliegue": int(video["pliegue"].iloc[0]),
                "clase": int(clase),
                "ventana_ini_s": ini,
                **_caracteristicas(tramo, cfg["fps_muestreo"]),
            })
    return pd.DataFrame(filas)


def secuencias_ventanas(df, cfg=None):
    """Secuencias para la GRU. (Persona B)

    Devuelve (meta, X):
      meta: tabla con persona, pliegue, clase, ventana_ini_s (una fila por ventana)
      X: array (n_ventanas, ventana_s * fps, n_canales) en una rejilla regular de tiempo.
    Los huecos sin cara se rellenan con el último valor válido. EAR calibrado como
    en las características, pitch relativo, MAR sin tocar.
    """
    cfg = cfg or leer_config()
    fps = cfg["fps_muestreo"]
    n_pasos = int(cfg["ventana_s"] * fps)
    meta, secuencias = [], []
    for (persona, clase), video in df.groupby(["persona", "clase"]):
        video = calibrar(video.sort_values("t_s"), cfg["calibracion_s"])
        canales = video[CANALES_SECUENCIA].copy()
        canales["ear_izq"] = video["ear_izq_rel"]
        canales["ear_der"] = video["ear_der_rel"]
        canales["pitch"] = video["pitch_rel"]
        canales = canales.ffill().bfill().to_numpy(dtype=np.float32)
        tiempos = video["t_s"].to_numpy()
        for ini, _ in _ventanas_de_un_video(video, cfg):
            rejilla = ini + np.arange(n_pasos) / fps
            idx = np.clip(np.searchsorted(tiempos, rejilla), 0, len(tiempos) - 1)
            secuencias.append(canales[idx])
            meta.append({"persona": persona, "pliegue": int(video["pliegue"].iloc[0]),
                         "clase": int(clase), "ventana_ini_s": ini})
    return pd.DataFrame(meta), np.stack(secuencias)


if __name__ == "__main__":
    datos = cargar_features()
    print(f"{datos['persona'].nunique()} personas, {len(datos)} filas")
    tabla = caracteristicas_ventanas(datos)
    print(f"{len(tabla)} ventanas")
    resumen = tabla.groupby("clase")[["perclos", "parpadeos_min", "cierre_max_s",
                                      "bostezos", "pitch_medio"]].mean()
    print("\nMedia de algunas características por clase:")
    print(resumen.round(3))