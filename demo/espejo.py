"""Demo 2: el espejo vigila y responde de forma escalonada.

Acumula indicadores, resume ventanas de 60 s cada 15 s y aplica el método base con los
umbrales de demo/umbrales.json (ver demo/ajustar_umbrales.py). Respuesta:
  Nivel 0  registrar (consola).
  Nivel 1  3 ventanas positivas seguidas: pregunta en pantalla si la persona está bien.
  Nivel 2  sin respuesta tras --espera segundos: SIMULA el aviso a un contacto de confianza
           (mensaje en consola; no se envía nada).
Si hay poca cara en la ventana, se abstiene. No se guarda ninguna imagen.

Uso (desde la raíz del repositorio, en Windows para tener webcam):
    python -m demo.espejo                       # webcam
    python -m demo.espejo --espera 20           # espera corta para la grabación
    python -m demo.espejo --video data/Fold3_part2/31/10.mp4
    python -m demo.espejo --csv features/p31_c10.csv --velocidad 50 --espera 3   # sin cámara

En pantalla: ESPACIO = "estoy bien"; Q o Esc = salir.
Con el vídeo o el CSV la sesión empieza con el vídeo de somnolencia, que es lo que se quiere
enseñar. Para ver también el caso normal, usa p31_c0.csv.
"""
import argparse
import time

import pandas as pd

from demo.motor import RUTA_UMBRALES, Monitor, cargar_umbrales
from src.comun.indicadores import COLUMNAS
from src.comun.ventanas import leer_config

COLORES = {0: (80, 200, 80), 1: (0, 200, 255), 2: (60, 60, 255)}


def repetir_csv(ruta, velocidad, fps):
    """Reproduce un CSV de indicadores (contrato C2) como si llegara en directo."""
    df = pd.read_csv(ruta).sort_values("t_s")
    pausa = 0.0 if velocidad <= 0 else 1.0 / fps / velocidad
    for _, f in df.iterrows():
        ind = {c: (None if pd.isna(f[c]) else float(f[c])) for c in COLUMNAS}
        ind["cara_ok"] = int(f["cara_ok"])
        yield float(f["t_s"]), None, ind
        if pausa:
            time.sleep(pausa)


def mostrar(ev, registro):
    if ev["tipo"] == "ventana":
        registro.append({k: ev[k] for k in ("ventana_ini_s", "perclos", "cierre_max_s", "pct_cara",
                                            "positiva", "seguidas", "nivel")})
        if ev["positiva"] is None:
            veredicto = "ABSTENCION (poca cara)"
        else:
            veredicto = "positiva" if ev["positiva"] else "normal"
        print(f"[nivel {ev['nivel']}] ventana {ev['ventana_ini_s']:4.0f}-{ev['ventana_fin_s']:4.0f} s: "
              f"PERCLOS {ev['perclos']:.2f}, cierre max {ev['cierre_max_s']:.1f} s, "
              f"cara {ev['pct_cara'] * 100:3.0f} % -> {veredicto}  (seguidas {ev['seguidas']})", flush=True)
        if ev.get("pregunta"):
            print("[nivel 1] >>> Pregunta en pantalla: ¿Está bien? Pulse ESPACIO", flush=True)
    elif ev["tipo"] == "calibrado":
        print("Calibración hecha: vigilando.", flush=True)
    elif ev["tipo"] == "recalibrando":
        print(f"Poca cara en la calibración ({ev['pct_cara'] * 100:.0f} %): empiezo de nuevo.", flush=True)
    elif ev["tipo"] == "aviso_contacto":
        print("[nivel 2] >>> SIMULACIÓN: aviso enviado al contacto de confianza "
              "(sin respuesta de la persona).", flush=True)
    elif ev["tipo"] == "confirmada":
        print("[nivel 0] La persona ha confirmado que está bien. Vuelvo a vigilar.", flush=True)


def dibujar(frame, monitor, ahora, hasta_nivel2, ind, ventana=None):
    import cv2
    from demo.webcam import dibujar_indicadores, texto
    dibujar_indicadores(frame, ind)
    alto = frame.shape[0]
    if ventana is not None:   # resumen de la última ventana de 60 s
        if ventana["positiva"] is None:
            linea = "Ventana: poca cara, se abstiene"
        else:
            linea = (f"Ventana: PERCLOS {ventana['perclos']:.2f}  cierre {ventana['cierre_max_s']:.1f} s  "
                     f"-> {'positiva' if ventana['positiva'] else 'normal'} ({ventana['seguidas']} seguidas)")
        texto(frame, linea, 100, (0, 200, 255) if ventana["positiva"] else (255, 255, 255))
    if monitor.calibrando:
        texto(frame, f"Calibrando: mire al espejo con los ojos normales ({monitor.segundos_de_sesion():.0f} s)",
              alto - 44, COLORES[1])
    elif ahora < hasta_nivel2:
        cv2.rectangle(frame, (0, alto - 90), (frame.shape[1], alto), (0, 0, 120), -1)
        texto(frame, "NIVEL 2: aviso enviado al contacto de confianza (simulado)", alto - 52, (255, 255, 255))
    elif monitor.nivel == 1:
        cv2.rectangle(frame, (0, alto - 110), (frame.shape[1], alto), (0, 90, 120), -1)
        texto(frame, "NIVEL 1:  Esta bien?  Pulse ESPACIO", alto - 70, (255, 255, 255))
        texto(frame, f"Si no responde, se avisara en {monitor.segundos_restantes(ahora):.0f} s", alto - 40,
              (255, 255, 255))
    else:
        texto(frame, "Nivel 0: vigilando", alto - 44, COLORES[0])
    texto(frame, "No se guarda ninguna imagen", alto - 12, (200, 200, 200))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--csv", help="reproducir un CSV de indicadores en lugar de usar cámara")
    ap.add_argument("--velocidad", type=float, default=1.0, help="solo con --csv; 0 = lo más rápido posible")
    ap.add_argument("--espera", type=float, default=60.0, help="segundos hasta avisar al contacto (nivel 2)")
    ap.add_argument("--min-cara", type=float, default=0.7, help="mínimo de cara visible en una ventana")
    ap.add_argument("--umbrales", default=str(RUTA_UMBRALES))
    ap.add_argument("--umbral-perclos", type=float, help="sustituye al del fichero (pruebas)")
    ap.add_argument("--umbral-cierre", type=float, help="sustituye al del fichero (pruebas)")
    ap.add_argument("--seguidas", type=int, help="ventanas positivas seguidas para preguntar "
                    "(por defecto, las del fichero de umbrales o config.yaml)")
    ap.add_argument("--responder-tras", type=float,
                    help="solo sin pantalla: simula que la persona responde tras N segundos")
    ap.add_argument("--log", help="guarda un CSV con el resumen de cada ventana (solo números)")
    args = ap.parse_args()

    cfg = leer_config()
    u1, u2, seguidas = args.umbral_perclos, args.umbral_cierre, args.seguidas
    if u1 is None or u2 is None or seguidas is None:
        try:
            datos = cargar_umbrales(args.umbrales)
        except FileNotFoundError:
            if u1 is None or u2 is None:
                raise SystemExit(f"No encuentro {args.umbrales}. Genéralo con: python -m demo.ajustar_umbrales")
            datos = {}
        u1 = float(datos["perclos"]) if u1 is None else u1
        u2 = float(datos["cierre_max_s"]) if u2 is None else u2
        seguidas = int(datos.get("seguidas", cfg["ventanas_consecutivas"])) if seguidas is None else seguidas
    cfg = dict(cfg, ventanas_consecutivas=seguidas)  # solo para la demo; config.yaml no se toca
    monitor = Monitor(u1, u2, cfg, args.min_cara, args.espera)
    print(f"Método base: PERCLOS >= {u1:.3f} o cierre máximo >= {u2:.2f} s | "
          f"aviso con {cfg['ventanas_consecutivas']} ventanas seguidas | espera {args.espera:.0f} s")

    pantalla = args.csv is None
    if args.csv:
        fuente, cap = repetir_csv(args.csv, args.velocidad, cfg["fps_muestreo"]), None
    else:
        import cv2
        from demo.webcam import flujo
        cap = cv2.VideoCapture(args.video if args.video else args.camara)
        if not cap.isOpened():
            raise SystemExit("No puedo abrir la cámara/vídeo.")
        fuente = flujo(cap, args.video is None, cfg["fps_muestreo"])

    registro, ultimo, hasta_nivel2, ventana = [], None, 0.0, None
    t_pregunta = None
    for t_s, frame, ind in fuente:
        ahora = time.monotonic()
        eventos = []
        if ind is not None:
            ultimo = ind
            eventos += monitor.anadir(t_s, ind, ahora)
        if monitor.nivel == 1 and t_pregunta is None:
            t_pregunta = ahora
        if (not pantalla and args.responder_tras is not None and t_pregunta is not None
                and ahora - t_pregunta >= args.responder_tras):
            eventos.append(monitor.confirmar())
        eventos.append(monitor.comprobar(ahora))
        for ev in filter(None, eventos):
            mostrar(ev, registro)
            if ev["tipo"] == "ventana":
                ventana = ev
            if ev["tipo"] == "aviso_contacto":
                hasta_nivel2 = ahora + 6
            if ev["tipo"] in ("aviso_contacto", "confirmada"):
                t_pregunta = None

        if pantalla and frame is not None:
            import cv2
            dibujar(frame, monitor, ahora, hasta_nivel2, ultimo, ventana)
            cv2.imshow("Espejo inteligente", frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla == 32:
                ev = monitor.confirmar()
                if ev:
                    mostrar(ev, registro)
                    t_pregunta = None

    if cap is not None:
        import cv2
        cap.release()
        cv2.destroyAllWindows()
    if args.log and registro:
        pd.DataFrame(registro).to_csv(args.log, index=False)
        print(f"Resumen de ventanas guardado en {args.log} (solo números)")


if __name__ == "__main__":
    main()
