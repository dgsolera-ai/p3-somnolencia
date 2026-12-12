"""Graba en un mp4 la demo del espejo sobre dos vídeos, lado a lado y acelerada.

Cada lado es un espejo completo e independiente (demo/motor.py) con la misma interfaz que
el modo webcam (demo/espejo.py): indicadores, PERCLOS y cierre de la última ventana, estado
(calibrando / nivel 0 / pregunta del nivel 1 / aviso del nivel 2). Para la presentación:

  - Acelerado: se procesa a 10 fps de TIEMPO DE VÍDEO sin esperar al reloj real, y el mp4 se
    escribe a 10 × ACELERAR fps, así que 1 s de vídeo dura 1/ACELERAR s en la grabación. El
    reloj del espejo es el del vídeo, así que la espera de la pregunta (--espera) también va
    en segundos de vídeo y se acelera igual.
  - Nadie contesta a la pregunta: el espejo pasa solo de preguntar a avisar.
  - Privacidad: la cara se difumina y encima se dibujan los puntos faciales. Si en un
    fotograma no se detecta la cara, se difumina la última zona conocida (o todo el
    fotograma si aún no se ha visto ninguna). El mp4 es para la presentación: NO se sube
    al repositorio (presentacion/*.mp4 está en .gitignore).
  - Con --solo-puntos no se usa NINGÚN píxel del vídeo: cada fotograma se sustituye por un
    fondo oscuro y solo se dibujan los puntos faciales y la interfaz. MediaPipe sigue leyendo
    el vídeo para detectar los puntos, pero la imagen no llega al mp4. Es lo que se puede
    publicar (por ejemplo, el GIF del README).

El mp4 se escribe con cv2.VideoWriter (códec mp4v) y, si hay ffmpeg, se convierte a H.264,
que es lo que reproducen los navegadores en <video>.

Uso (desde la raíz del repositorio):
    python -m demo.grabar --alerta data/Fold3_part2/33/0.mp4 \\
        --somnolencia data/Fold3_part2/33/10.mp4 --umbrales-sin p33 \\
        --acelerar 5 --espera 30 --max-salida 120 --salida presentacion/demo.mp4
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from demo.espejo import dibujar, mostrar
from demo.motor import Monitor
from demo.webcam import texto
from src.comun.indicadores import OJO_DER, OJO_IZQ, a_pixeles, indicadores
from src.comun.particion import rondas
from src.comun.ventanas import caracteristicas_ventanas, cargar_features, leer_config
from src.datos.extraer import crear_detector
from src.modelos.baseline import ajustar_umbrales

AZUL_OSCURO = (58, 48, 18)       # #12303a del póster, en BGR
ALTO_CABECERA = 70
# El espejo no guarda imágenes; este mp4 lo graba aparte el script, solo para la presentación.
AVISO_GRABACION = "Grabacion solo para esta demo (video publico UTA-RLDD): el espejo no guarda imagenes"
AVISO_SOLO_PUNTOS = "Solo puntos faciales: no se muestra ninguna imagen del video. El espejo no guarda imagenes"
FONDO_PUNTOS = (30, 24, 14)      # casi negro, azulado (BGR)


def umbrales_sin(persona, cfg):
    """Umbrales del método base aprendidos SIN la persona (pliegues de entrenamiento de su ronda)."""
    ventanas = caracteristicas_ventanas(cargar_features(), cfg)
    ventanas = ventanas[ventanas["clase"].isin(cfg["clases_principal"])].reset_index(drop=True)
    for pliegue, en_train, en_test in rondas(ventanas):
        if ventanas.loc[en_test, "persona"].eq(persona).any():
            _, u_perclos, u_cierre = ajustar_umbrales(ventanas[en_train], cfg)
            return pliegue, float(u_perclos), float(u_cierre)
    raise SystemExit(f"{persona} no está en ningún pliegue")


def muestras(ruta, fps_muestreo):
    """Fotogramas a fps_muestreo de tiempo de vídeo: genera (t_s, frame). Sin esperar al reloj."""
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise SystemExit(f"No puedo abrir {ruta}")
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    paso, siguiente, i = 1.0 / fps_muestreo, 0.0, 0
    while cap.grab():
        t = i / fps_video
        i += 1
        if t + 1e-6 < siguiente:
            continue
        while siguiente <= t + 1e-6:
            siguiente += paso
        ok, frame = cap.retrieve()
        if ok:
            yield round(t, 2), frame
    cap.release()


def difuminar_cara(frame, puntos):
    """Difumina una elipse amplia alrededor de la cara (incluye frente y parte del pelo)."""
    if puntos is None:
        frame[:] = cv2.GaussianBlur(frame, (0, 0), 25)
        return
    x, y, w, h = cv2.boundingRect(puntos.astype(np.int32))
    centro = (x + w // 2, y + h // 2 - h // 8)
    ejes = (int(w * 0.8), int(h * 0.95))
    mascara = np.zeros(frame.shape[:2], np.uint8)
    cv2.ellipse(mascara, centro, ejes, 0, 0, 360, 255, -1)
    # Pixelado + desenfoque: no se reconoce a la persona.
    pequeno = cv2.resize(frame, (max(frame.shape[1] // 24, 1), max(frame.shape[0] // 24, 1)),
                         interpolation=cv2.INTER_AREA)
    borroso = cv2.GaussianBlur(cv2.resize(pequeno, (frame.shape[1], frame.shape[0]),
                                          interpolation=cv2.INTER_LINEAR), (0, 0), 6)
    frame[mascara > 0] = borroso[mascara > 0]


def dibujar_puntos(frame, puntos):
    for x, y in puntos.astype(int):
        cv2.circle(frame, (x, y), 1, (235, 235, 235), -1, cv2.LINE_AA)
    for i in OJO_IZQ + OJO_DER:                      # los 6 puntos del EAR de cada ojo
        x, y = puntos[i].astype(int)
        cv2.circle(frame, (x, y), 4, (0, 220, 255), -1, cv2.LINE_AA)


class Lado:
    """Un espejo completo sobre un vídeo."""

    def __init__(self, ruta, titulo, u_perclos, u_cierre, cfg, args):
        self.titulo = titulo
        self.fuente = muestras(ruta, cfg["fps_muestreo"])
        self.monitor = Monitor(u_perclos, u_cierre, cfg, args.min_cara, args.espera)
        self.detector = crear_detector()
        self.ultimo, self.ventana, self.puntos = None, None, None
        self.hasta_nivel2, self.avisos = -1.0, 0
        self.mostrar_aviso_s = args.mostrar_aviso
        self.solo_puntos = args.solo_puntos

    def paso(self):
        """Procesa la siguiente muestra. Devuelve (t_s, fotograma dibujado) o None al acabar."""
        try:
            t, frame = next(self.fuente)
        except StopIteration:
            return None
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                   int(t * 1000))
        ind = indicadores(resultado, w, h)
        if resultado.face_landmarks:
            self.puntos = a_pixeles(resultado.face_landmarks[0], w, h)
        self.ultimo = ind

        eventos = self.monitor.anadir(t, ind, t) + [self.monitor.comprobar(t)]
        for ev in filter(None, eventos):
            print(f"[{self.titulo}] ", end="")
            mostrar(ev, [])
            if ev["tipo"] == "ventana":
                self.ventana = ev
            if ev["tipo"] == "aviso_contacto":
                self.hasta_nivel2 = t + self.mostrar_aviso_s
                self.avisos += 1

        if self.solo_puntos:
            frame = np.full_like(frame, FONDO_PUNTOS)   # a partir de aquí, ni un píxel del vídeo
        else:
            difuminar_cara(frame, self.puntos)
        if resultado.face_landmarks:
            dibujar_puntos(frame, self.puntos)
        dibujar(frame, self.monitor, t, self.hasta_nivel2, self.ultimo, self.ventana)
        return t, frame

    def cerrar(self):
        self.detector.close()


def cabecera(ancho, titulo, t, acelerar):
    banda = np.zeros((ALTO_CABECERA, ancho, 3), np.uint8)
    banda[:] = AZUL_OSCURO
    cv2.putText(banda, titulo, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    minuto = f"min {int(t // 60)}:{int(t % 60):02d}  (x{acelerar:g})"
    (w, _), _ = cv2.getTextSize(minuto, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(banda, minuto, (ancho - w - 16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 230, 235), 2,
                cv2.LINE_AA)
    return banda


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--alerta", required=True, help="vídeo de alerta (izquierda)")
    ap.add_argument("--somnolencia", required=True, help="vídeo de somnolencia (derecha)")
    ap.add_argument("--umbrales-sin", metavar="PERSONA",
                    help="usa los umbrales del método base aprendidos sin esta persona (p. ej. p33)")
    ap.add_argument("--umbral-perclos", type=float, help="umbral de PERCLOS (si no se usa --umbrales-sin)")
    ap.add_argument("--umbral-cierre", type=float, help="umbral de cierre máximo en s (ídem)")
    ap.add_argument("--acelerar", type=float, default=5.0, help="factor de aceleración del mp4")
    ap.add_argument("--espera", type=float, default=30.0,
                    help="segundos DE VÍDEO entre la pregunta y el aviso al contacto")
    ap.add_argument("--mostrar-aviso", type=float, default=30.0,
                    help="segundos DE VÍDEO que se ve el mensaje del aviso")
    ap.add_argument("--min-cara", type=float, default=0.7, help="mínimo de cara visible en una ventana")
    ap.add_argument("--max-salida", type=float, default=120.0, help="duración máxima del mp4 en segundos")
    ap.add_argument("--tras-aviso", type=float,
                    help="corta N segundos DE VÍDEO después del primer aviso del lado de somnolencia")
    ap.add_argument("--salida", default="presentacion/demo.mp4")
    ap.add_argument("--solo-puntos", action="store_true",
                    help="no usa la imagen: solo puntos faciales sobre fondo oscuro (publicable)")
    ap.add_argument("--ver", action="store_true", help="muestra también la grabación en una ventana")
    args = ap.parse_args()

    cfg = leer_config()
    if args.umbrales_sin:
        pliegue, u1, u2 = umbrales_sin(args.umbrales_sin, cfg)
        print(f"Umbrales aprendidos sin {args.umbrales_sin} (pliegue {pliegue}): "
              f"PERCLOS >= {u1:.3f} o cierre >= {u2:.2f} s")
    elif args.umbral_perclos is not None and args.umbral_cierre is not None:
        u1, u2 = args.umbral_perclos, args.umbral_cierre
    else:
        raise SystemExit("Indica --umbrales-sin PERSONA o --umbral-perclos y --umbral-cierre")

    lados = [Lado(args.alerta, "ALERTA", u1, u2, cfg, args),
             Lado(args.somnolencia, "SOMNOLENCIA", u1, u2, cfg, args)]
    fps_salida = cfg["fps_muestreo"] * args.acelerar
    t_max = args.max_salida * args.acelerar           # segundos de vídeo que caben
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    temporal = salida.with_name(salida.stem + "_mp4v.mp4")
    escritor, t_aviso, t = None, None, 0.0
    regla = f"PERCLOS >= {u1:.3f} o cierre >= {u2:.2f} s".replace(".", ",")
    titulo = (f"Espejo inteligente - {args.umbrales_sin} - metodo base aprendido sin esa persona: {regla}"
              if args.umbrales_sin else f"Espejo inteligente - metodo base: {regla}")

    try:
        while True:
            pasos = [lado.paso() for lado in lados]
            if any(p is None for p in pasos):
                break                                   # se acabó el vídeo más corto
            t = pasos[0][0]
            columnas = []
            for lado, (_, frame) in zip(lados, pasos):
                columnas.append(np.vstack([cabecera(frame.shape[1], lado.titulo, t, args.acelerar), frame]))
            separador = np.full((columnas[0].shape[0], 8, 3), 255, np.uint8)
            imagen = np.hstack([columnas[0], separador, columnas[1]])
            barra = np.zeros((72, imagen.shape[1], 3), np.uint8)
            barra[:] = AZUL_OSCURO
            texto(barra, titulo, 30, (255, 255, 255))
            cv2.putText(barra, AVISO_SOLO_PUNTOS if args.solo_puntos else AVISO_GRABACION, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 215, 222), 1,
                        cv2.LINE_AA)
            imagen = np.vstack([barra, imagen])
            imagen = imagen[: imagen.shape[0] // 2 * 2, : imagen.shape[1] // 2 * 2]  # H.264: lados pares

            if escritor is None:
                escritor = cv2.VideoWriter(str(temporal), cv2.VideoWriter_fourcc(*"mp4v"), fps_salida,
                                           (imagen.shape[1], imagen.shape[0]))
                if not escritor.isOpened():
                    raise SystemExit(f"No puedo escribir {temporal}")
            escritor.write(imagen)
            if args.ver:
                cv2.imshow("Grabando demo (Q para parar)", cv2.resize(imagen, None, fx=0.5, fy=0.5))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

            if t_aviso is None and lados[1].avisos:
                t_aviso = t
            if args.tras_aviso is not None and t_aviso is not None and t >= t_aviso + args.tras_aviso:
                break
            if t >= t_max:
                break
    finally:
        for lado in lados:
            lado.cerrar()
        if escritor is not None:
            escritor.release()
        if args.ver:
            cv2.destroyAllWindows()

    print(f"\nGrabados {t:.0f} s de vídeo -> {t / args.acelerar:.0f} s de mp4 (x{args.acelerar:g}). "
          f"Avisos al contacto: alerta {lados[0].avisos}, somnolencia {lados[1].avisos}.")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(temporal), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(salida)],
                       check=True)
        temporal.unlink()
        print(f"Guardado {salida} (H.264, se reproduce en el navegador)")
    else:
        temporal.replace(salida)
        print(f"Guardado {salida} en mp4v: sin ffmpeg, puede que el navegador no lo reproduzca")


if __name__ == "__main__":
    main()
