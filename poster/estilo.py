"""Estilo común de las figuras del póster (A2 vertical, 420 × 594 mm).

Las figuras se dibujan a su tamaño REAL de impresión: una columna del póster mide
unos 178 mm, así que un texto de 16 pt en la figura se imprime a 16 pt en el A2.
Se guardan en SVG (vectorial, para el póster) y en PNG (para revisarlas).
"""
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CARPETA = Path("poster/figuras")

MM = 1 / 25.4                 # pulgadas por milímetro
ANCHO_COLUMNA = 178 * MM
ANCHO_TOTAL = 380 * MM

# Paleta: cada color significa UN modelo, en todas las figuras y en el póster. Elegida para
# distinguirse también con deuteranopía, protanopía y tritanopía (ΔE mínimo ≈ 36, Machado 2009).
# Todo lo que no es un modelo (diagrama, umbrales, ejes) va en neutros.
VERDE_AZULADO = "#1a8a8a"   # método base
CORAL = "#e8684a"           # modelo clásico
INDIGO = "#2f3e8f"          # GRU
PIZARRA = "#12303a"         # neutro oscuro: cabecera, bloques del diagrama
TINTA = "#1f2937"
GRIS = "#6b7280"
GRIS_CLARO = "#d1d5db"
FONDO = "#f3f6f9"

COLOR_MODELO = {"baseline": VERDE_AZULADO, "clasico": CORAL, "gru": INDIGO}
NOMBRE_MODELO = {"baseline": "Método base", "clasico": "Modelo clásico", "gru": "GRU (5 semillas)"}

TEXTO = 16      # pt: lo mínimo que se lee a 1-2 m
EJES = 18
TITULO = 20


def aplicar():
    plt.rcParams.update({
        "font.family": "Roboto",
        "font.size": TEXTO,
        "axes.labelsize": EJES,
        "axes.titlesize": TITULO,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.edgecolor": GRIS,
        "axes.labelcolor": TINTA,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRIS_CLARO,
        "grid.linewidth": 0.8,
        "grid.alpha": 0.7,
        "xtick.color": TINTA,
        "ytick.color": TINTA,
        "xtick.labelsize": TEXTO,
        "ytick.labelsize": TEXTO,
        "legend.fontsize": TEXTO,
        "legend.frameon": False,
        "text.color": TINTA,
        "svg.fonttype": "path",   # el texto va como trazos: se ve igual en cualquier ordenador
        "axes.formatter.use_locale": False,
    })


def coma(x, decimales=2):
    """Número con coma decimal, como en el resto del póster (redondeo de 0,675 a 0,68)."""
    paso = Decimal(1).scaleb(-decimales)
    valor = Decimal(repr(round(float(x), 9))).quantize(paso, rounding=ROUND_HALF_UP)
    return f"{valor:.{decimales}f}".replace(".", ",")


def guardar(fig, nombre):
    CARPETA.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(CARPETA / f"{nombre}.{ext}", dpi=200 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Guardado {CARPETA / nombre}.svg y .png")
