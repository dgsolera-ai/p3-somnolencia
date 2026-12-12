"""Demo 1: webcam en directo con EAR, MAR y pitch sobre la imagen.

Usa indicadores() de src/comun/indicadores.py (las mismas fórmulas del entrenamiento) y el
detector de src/datos/extraer.py (MediaPipe en modo VIDEO). No guarda nada: ni imágenes ni
números.

Uso (desde la raíz del repositorio, en Windows para tener webcam):
    python -m demo.webcam                 # webcam 0
    python -m demo.webcam --camara 1
    python -m demo.webcam --video data/Fold3_part2/31/10.mp4
Salir con Q o Esc.
"""
import argparse
import time

import cv2
import mediapipe as mp

from src.comun.indicadores import indicadores
from src.datos.extraer import crear_detector
from src.comun.ventanas import leer_config


def flujo(cap, es_webcam, fps_muestreo):
    """Genera (t_s, frame, indicadores). 'indicadores' es None en los fotogramas que no se muestrean.

    Se muestrea a fps_muestreo (10 fps, como en el entrenamiento); el resto de fotogramas solo
    se devuelven para mostrar la imagen con fluidez. En webcam el tiempo es el reloj real; en un
    fichero, el tiempo del vídeo.
    """
    paso = 1.0 / fps_muestreo
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    inicio = time.monotonic()
    siguiente, i = 0.0, 0
    with crear_detector() as detector:
        while cap.grab():
            t = (time.monotonic() - inicio) if es_webcam else i / fps_video
            i += 1
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if es_webcam:
                frame = cv2.flip(frame, 1)  # efecto espejo
            ind = None
            if t + 1e-6 >= siguiente:
                while siguiente <= t + 1e-6:
                    siguiente += paso
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ind = indicadores(detector.detect_for_video(imagen, int(t * 1000)), w, h)
            yield round(t, 2), frame, ind


def texto(frame, linea, y, color=(255, 255, 255)):
    # Fondo oscurecido + una sola capa de texto: legible en OpenCV 4 y 5.
    # Sin tildes ni signos especiales: no todas las versiones de OpenCV los dibujan.
    escala, grosor = 0.65, 2
    (w, h), base = cv2.getTextSize(linea, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    if w > frame.shape[1] - 24:  # si no cabe, se encoge en vez de cortarse
        escala *= (frame.shape[1] - 24) / w
        (w, h), base = cv2.getTextSize(linea, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    y0, y1 = max(y - h - 6, 0), min(y + base + 4, frame.shape[0])
    x0, x1 = 6, min(12 + w + 6, frame.shape[1])
    zona = frame[y0:y1, x0:x1]
    zona[:] = (zona * 0.35).astype(frame.dtype)
    cv2.putText(frame, linea, (12, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)

def dibujar_indicadores(frame, ind):
    if not ind or not ind.get("cara_ok"):
        texto(frame, "Cara no detectada", 28, (80, 80, 255))
        return
    ear = (ind["ear_izq"] + ind["ear_der"]) / 2
    texto(frame, f"EAR   {ear:.2f}  (izq {ind['ear_izq']:.2f}  der {ind['ear_der']:.2f})", 28)
    texto(frame, f"MAR   {ind['mar']:.2f}", 52)
    texto(frame, f"Pitch {ind['pitch']:+.0f} grados   Yaw {ind['yaw']:+.0f}   Roll {ind['roll']:+.0f}", 76)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--video", help="usar un fichero de vídeo en lugar de la webcam")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video if args.video else args.camara)
    if not cap.isOpened():
        raise SystemExit("No puedo abrir la cámara/vídeo. Prueba con --camara 1 o cierra otras apps que la usen.")
    fps = leer_config()["fps_muestreo"]
    ultimo = None
    for _, frame, ind in flujo(cap, args.video is None, fps):
        if ind is not None:
            ultimo = ind
        dibujar_indicadores(frame, ultimo)
        texto(frame, "Q para salir  |  no se guarda ninguna imagen", frame.shape[0] - 12, (200, 200, 200))
        cv2.imshow("Espejo - indicadores", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
