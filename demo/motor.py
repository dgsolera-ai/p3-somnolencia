"""Lógica del espejo: del flujo de indicadores a la respuesta escalonada.

No usa vídeo ni MediaPipe: recibe indicadores ya calculados (los de
src/comun/indicadores.py), así que se puede probar con un CSV. Las ventanas se calibran
y se resumen con las mismas funciones que el entrenamiento (src/comun/ventanas.py), para
que la demo mida exactamente lo mismo que el modelo.

Qué hace, en orden:
  1. Calibración: con los primeros 30 s (config.yaml) se fija el nivel normal de los ojos
     y la altura de la cámara. Se asume que la persona está despierta y mirando al espejo.
     Si en esos 30 s se ve poca cara, se descarta y se vuelve a calibrar.
  2. Cada 15 s, a partir de los 60 s, se resume la última ventana de 60 s.
  3. Método base: la ventana es positiva si PERCLOS >= u1 o cierre máximo >= u2.
  4. Si hay poca cara en la ventana, el espejo se abstiene (no decide, y la racha se corta).
  5. Respuesta escalonada:
       Nivel 0: registrar.
       Nivel 1: 3 ventanas positivas seguidas -> preguntar en pantalla si la persona está bien.
       Nivel 2: sin respuesta tras 'espera_s' segundos -> avisar a un contacto (simulado).

Privacidad: solo se guardan números (indicadores), nunca imágenes.
"""
import json
from pathlib import Path

import pandas as pd

from src.comun.indicadores import COLUMNAS
from src.comun.ventanas import caracteristicas_ventanas, leer_config

RUTA_UMBRALES = Path(__file__).with_name("umbrales.json")
PCT_CARA_CALIBRACION = 0.6   # mínimo de cara visible en los 30 s de calibración
NUMERICAS = [c for c in COLUMNAS if c != "cara_ok"]


def cargar_umbrales(ruta=RUTA_UMBRALES):
    """Lee demo/umbrales.json: perclos, cierre_max_s y, si existe, seguidas."""
    with open(ruta) as f:
        return json.load(f)


class Monitor:
    def __init__(self, umbral_perclos, umbral_cierre_s, cfg=None, min_cara=0.7, espera_s=60.0):
        self.cfg = cfg or leer_config()
        self.u_perclos = umbral_perclos
        self.u_cierre = umbral_cierre_s
        self.min_cara = min_cara
        self.espera_s = espera_s
        self.reiniciar(0.0)

    # ---- estado -----------------------------------------------------------------
    def reiniciar(self, t0):
        self.t0 = t0
        self.filas = []
        self.siguiente_ini = 0.0
        self.seguidas = 0
        self.nivel = 0
        self.t_pregunta = None
        self.calibrado = False

    @property
    def calibrando(self):
        return not self.calibrado

    def segundos_de_sesion(self):
        return self.filas[-1]["t_s"] if self.filas else 0.0

    # ---- entrada de datos ---------------------------------------------------------
    def anadir(self, t_s, indicadores, ahora):
        """Añade una muestra (10 por segundo). Devuelve la lista de eventos que provoca."""
        t = t_s - self.t0
        self.filas.append({"persona": "demo", "pliegue": 0, "clase": 0, "t_s": t,
                           **{c: indicadores.get(c) for c in COLUMNAS}})
        eventos = []
        cal_s = self.cfg["calibracion_s"]

        if not self.calibrado and t >= cal_s:
            calib = [f for f in self.filas if f["t_s"] < cal_s]
            pct = sum(1 for f in calib if f["cara_ok"] == 1) / max(len(calib), 1)
            if pct < PCT_CARA_CALIBRACION:
                self.reiniciar(t_s)
                return [{"tipo": "recalibrando", "pct_cara": pct}]
            self.calibrado = True
            eventos.append({"tipo": "calibrado", "t_s": t})

        while self.calibrado and t >= self.siguiente_ini + self.cfg["ventana_s"]:
            eventos.append(self._cerrar_ventana(self.siguiente_ini, ahora))
            self.siguiente_ini += self.cfg["paso_s"]
            self._podar()
        return eventos

    def _podar(self):
        cal_s = self.cfg["calibracion_s"]
        self.filas = [f for f in self.filas if f["t_s"] < cal_s or f["t_s"] >= self.siguiente_ini]

    # ---- una ventana --------------------------------------------------------------
    def _cerrar_ventana(self, ini, ahora):
        fin = ini + self.cfg["ventana_s"]
        cal_s = self.cfg["calibracion_s"]
        tras = next(f for f in self.filas if f["t_s"] >= fin)  # fija la duración que exige ventanas.py
        usadas = [f for f in self.filas if f["t_s"] < cal_s or ini <= f["t_s"] < fin] + [tras]
        df = pd.DataFrame(usadas)
        for c in NUMERICAS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["cara_ok"] = df["cara_ok"].fillna(0).astype(int)

        tabla = caracteristicas_ventanas(df, self.cfg)
        fila = tabla[tabla["ventana_ini_s"] == ini].iloc[0]
        pct_cara = float(fila.get("pct_cara", 0.0))

        if pct_cara < self.min_cara:
            positiva = None  # abstención: poca cara, no se decide
            perclos = cierre = float("nan")
        else:
            perclos, cierre = float(fila["perclos"]), float(fila["cierre_max_s"])
            positiva = bool(perclos >= self.u_perclos or cierre >= self.u_cierre)

        self.seguidas = self.seguidas + 1 if positiva else 0
        evento = {"tipo": "ventana", "ventana_ini_s": ini, "ventana_fin_s": fin,
                  "perclos": perclos, "cierre_max_s": cierre, "pct_cara": pct_cara,
                  "positiva": positiva, "seguidas": self.seguidas, "nivel": self.nivel}

        if self.nivel == 0 and self.seguidas >= self.cfg["ventanas_consecutivas"]:
            self.nivel = 1
            self.t_pregunta = ahora
            evento["nivel"] = 1
            evento["pregunta"] = True
        return evento

    # ---- respuesta escalonada -----------------------------------------------------------
    def segundos_restantes(self, ahora):
        if self.nivel != 1:
            return None
        return max(0.0, self.espera_s - (ahora - self.t_pregunta))

    def comprobar(self, ahora):
        """Nivel 1 -> nivel 2 si la persona no responde a tiempo."""
        if self.nivel == 1 and ahora - self.t_pregunta >= self.espera_s:
            self.nivel = 0   # tras avisar, vuelve a vigilar desde cero
            self.seguidas = 0
            return {"tipo": "aviso_contacto"}
        return None

    def confirmar(self):
        """La persona dice que está bien (nivel 1 -> nivel 0)."""
        if self.nivel == 1:
            self.nivel = 0
            self.seguidas = 0
            return {"tipo": "confirmada"}
        return None
