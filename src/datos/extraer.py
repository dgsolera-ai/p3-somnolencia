"""Extrae los indicadores faciales (contrato C2) de los vídeos de UTA-RLDD.

Genera un CSV por vídeo en features/, con una fila por fotograma muestreado.

Uso (desde la raíz del repositorio):
    python -m src.datos.extraer --videos data/Fold1_part2 --pliegue 1
"""
import argparse
import re
import time
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd
import yaml
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.comun.indicadores import COLUMNAS, indicadores

EXTENSIONES = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}
MODELO = "models/face_landmarker.task"
ANCHO_MAX = 960  # reducimos los vídeos grandes: el EAR es un cociente y no cambia


def leer_fps_muestreo(ruta="config.yaml", defecto=10):
    try:
        with open(ruta) as f:
            return yaml.safe_load(f)["fps_muestreo"]
    except (FileNotFoundError, KeyError, TypeError):
        print(f"Aviso: no encuentro fps_muestreo en {ruta}; uso {defecto}")
        return defecto


def identificar(ruta_video):
    """Persona = número de la carpeta del vídeo; clase = número del nombre (0, 5 o 10)."""
    persona = re.search(r"\d+", ruta_video.parent.name)
    clase = re.match(r"\d+", ruta_video.stem)
    if not persona or not clase or int(clase.group()) not in (0, 5, 10):
        return None
    return f"p{int(persona.group()):02d}", int(clase.group())


def crear_detector():
    opciones = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODELO),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(opciones)


def procesar_video(ruta, fps_muestreo):
    filas = []
    cap = cv2.VideoCapture(str(ruta))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    paso = 1.0 / fps_muestreo
    siguiente_t = 0.0
    i = 0
    # Un detector nuevo por vídeo: el modo VIDEO exige tiempos siempre crecientes.
    with crear_detector() as detector:
        while cap.grab():
            t = i / fps_video
            i += 1
            if t + 1e-6 < siguiente_t:
                continue  # fotograma descartado por el submuestreo
            while siguiente_t <= t + 1e-6:
                siguiente_t += paso
            ok, frame = cap.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if w > ANCHO_MAX:
                frame = cv2.resize(frame, (ANCHO_MAX, round(h * ANCHO_MAX / w)))
                h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            resultado = detector.detect_for_video(imagen, int(t * 1000))
            filas.append({"t_s": round(t, 2), **indicadores(resultado, w, h)})
    cap.release()
    return filas


def main():
    ap = argparse.ArgumentParser(description="Extrae EAR, MAR y pose de los vídeos")
    ap.add_argument("--videos", required=True, type=Path, help="carpeta con los vídeos")
    ap.add_argument("--pliegue", required=True, type=int, choices=range(1, 6))
    ap.add_argument("--salida", default=Path("features"), type=Path)
    ap.add_argument("--personas", nargs="*", help="solo estas, p. ej. p01 p07 (por defecto todas)")
    args = ap.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    fps = leer_fps_muestreo()
    videos = sorted(p for p in args.videos.rglob("*") if p.suffix.lower() in EXTENSIONES)
    print(f"{len(videos)} vídeos encontrados en {args.videos}")

    for ruta in videos:
        ident = identificar(ruta)
        if ident is None:
            print(f"Salto (nombre no reconocido): {ruta}")
            continue
        persona, clase = ident
        if args.personas and persona not in args.personas:
            continue
        destino = args.salida / f"{persona}_c{clase}.csv"
        if destino.exists():
            print(f"Ya existe, salto: {destino.name}")
            continue

        inicio = time.time()
        df = pd.DataFrame(procesar_video(ruta, fps))
        df.insert(0, "clase", clase)
        df.insert(0, "pliegue", args.pliegue)
        df.insert(0, "persona", persona)
        df = df[["persona", "pliegue", "clase", "t_s", *COLUMNAS]]

        temporal = destino.with_suffix(".tmp")  # si se corta a medias, no queda un CSV incompleto
        df.to_csv(temporal, index=False)
        temporal.rename(destino)
        print(f"{destino.name}: {len(df)} filas, cara detectada en el "
              f"{df['cara_ok'].mean() * 100:.0f} %, {time.time() - inicio:.0f} s")


if __name__ == "__main__":
    main()