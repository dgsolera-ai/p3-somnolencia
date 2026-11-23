"""Indicadores faciales (EAR, MAR y pose) a partir de los puntos de MediaPipe.

Fuente única de las fórmulas: lo usan extraer.py (Persona A) y la demo de webcam (Persona B).
"""
import numpy as np

# Índices de la malla de MediaPipe (478 puntos). Orden: p1, p2, p3, p4, p5, p6.
# "izq" = ojo que aparece a la IZQUIERDA de la imagen.
OJO_IZQ = [33, 160, 158, 133, 153, 144]
OJO_DER = [362, 385, 387, 263, 373, 380]

# Boca: comisuras y tres pares de puntos (labio superior, labio inferior).
BOCA_COMISURAS = (61, 291)
BOCA_VERTICALES = [(81, 178), (13, 14), (311, 402)]

COLUMNAS = ["ear_izq", "ear_der", "mar", "pitch", "yaw", "roll", "cara_ok"]


def a_pixeles(landmarks, ancho, alto):
    """MediaPipe da x, y normalizadas entre 0 y 1; las pasamos a píxeles."""
    return np.array([[p.x * ancho, p.y * alto] for p in landmarks], dtype=np.float32)


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def ear(puntos, indices):
    p1, p2, p3, p4, p5, p6 = (puntos[i] for i in indices)
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * _dist(p1, p4))


def mar(puntos):
    izq, der = BOCA_COMISURAS
    aperturas = sum(_dist(puntos[a], puntos[b]) for a, b in BOCA_VERTICALES)
    return aperturas / (len(BOCA_VERTICALES) * _dist(puntos[izq], puntos[der]))


def pose_desde_matriz(matriz):
    """Ángulos de la cabeza en grados a partir de la matriz 4x4 de MediaPipe."""
    R = np.asarray(matriz)[:3, :3]
    pitch = -np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float(pitch), float(yaw), float(roll)


def indicadores(resultado, ancho, alto):
    """Convierte el resultado de FaceLandmarker en un diccionario con las columnas del CSV."""
    if not resultado.face_landmarks:
        return {**{c: None for c in COLUMNAS[:-1]}, "cara_ok": 0}

    puntos = a_pixeles(resultado.face_landmarks[0], ancho, alto)
    pitch, yaw, roll = pose_desde_matriz(resultado.facial_transformation_matrixes[0])
    return {
        "ear_izq": round(ear(puntos, OJO_IZQ), 4),
        "ear_der": round(ear(puntos, OJO_DER), 4),
        "mar": round(mar(puntos), 4),
        "pitch": round(pitch, 2),
        "yaw": round(yaw, 2),
        "roll": round(roll, 2),
        "cara_ok": 1,
    }