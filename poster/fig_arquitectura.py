"""Diagrama de bloques de la arquitectura del servicio (banda a todo el ancho del póster).

Cámara → MediaPipe → ventanas → modelo → decisión suavizada → respuesta del espejo, todo
dentro del espejo (procesado en el borde). Colores: azul = captura y señales, naranja =
modelo y decisión, verde = respuesta a la persona. Se dibuja en milímetros reales.

Uso (desde la raíz del repositorio):
    python -m poster.fig_arquitectura
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from poster import estilo

ANCHO, ALTO = 380, 96          # mm
Y0, ALTO_BLOQUE = 26, 58       # base y altura de los bloques
CUERPO = 16                    # pt del texto de los bloques

BLOQUES = [
    # (ancho mm, color, título, texto)
    (50, estilo.AZUL, "Cámara\ndel espejo", "vídeo a 10 fps\nla imagen\nno se guarda"),
    (56, estilo.AZUL, "MediaPipe\n(puntos faciales)", "478 puntos\nEAR · MAR\npose de la cabeza"),
    (60, estilo.AZUL, "Ventanas\nde 60 s", "cada 15 s\ncalibradas (30 s)\nPERCLOS · cierres\nbostezos"),
    (52, estilo.NARANJA, "Modelo", "método base\nRF / XGBoost\nGRU"),
    (56, estilo.NARANJA, "Decisión\nsuavizada", "aviso con 3\nventanas seguidas\nse abstiene\nsin cara"),
    (54, estilo.VERDE, "Respuesta\ndel espejo", "0 · registra\n1 · pregunta\n2 · avisa a un\ncontacto"),
]


def main():
    estilo.aplicar()
    fig = plt.figure(figsize=(ANCHO * estilo.MM, ALTO * estilo.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, ANCHO)
    ax.set_ylim(0, ALTO)
    ax.axis("off")

    hueco = (ANCHO - 8 - sum(b[0] for b in BLOQUES)) / (len(BLOQUES) - 1)
    # Recinto del borde: todo el procesado ocurre dentro del espejo.
    ax.add_patch(FancyBboxPatch((1.5, 11), ANCHO - 3, ALTO - 12, boxstyle="round,pad=0,rounding_size=4",
                                fc=estilo.FONDO, ec=estilo.GRIS, lw=1.8, ls=(0, (6, 4))))
    ax.text(8, ALTO - 5.5, "DENTRO DEL ESPEJO · PROCESADO EN EL BORDE · NINGUNA IMAGEN SE GUARDA NI SALE",
            fontsize=CUERPO, fontweight="bold", color=estilo.GRIS, va="center")

    x = 4
    centros = []
    for ancho, color, titulo, texto in BLOQUES:
        ax.add_patch(FancyBboxPatch((x, Y0), ancho, ALTO_BLOQUE, boxstyle="round,pad=0,rounding_size=3",
                                    fc="white", ec=color, lw=3))
        ax.text(x + ancho / 2, Y0 + ALTO_BLOQUE - 4, titulo, ha="center", va="top", fontsize=19,
                fontweight="bold", color=color, linespacing=1.0)
        ax.text(x + ancho / 2, Y0 + ALTO_BLOQUE - 20.5, texto, ha="center", va="top",
                fontsize=CUERPO, color=estilo.TINTA, linespacing=1.2)
        centros.append((x, x + ancho))
        x += ancho + hueco

    for (_, fin), (ini, _) in zip(centros, centros[1:]):
        ax.add_patch(FancyArrowPatch((fin + 1, Y0 + ALTO_BLOQUE / 2), (ini - 1, Y0 + ALTO_BLOQUE / 2),
                                     arrowstyle="-|>", mutation_scale=22, lw=2.5, color=estilo.TINTA))

    # Qué se conserva: desde MediaPipe en adelante, solo números.
    ini_numeros, fin_numeros = centros[1][0], centros[-1][1]
    ax.annotate("", xy=(ini_numeros, Y0 - 4), xytext=(fin_numeros, Y0 - 4),
                arrowprops=dict(arrowstyle="-", color=estilo.AZUL, lw=2.5))
    ax.text((ini_numeros + centros[-2][1]) / 2, Y0 - 6.5,
            "desde aquí solo se conservan números: EAR, MAR y ángulos de la cabeza",
            ha="center", va="top", fontsize=CUERPO, color=estilo.AZUL)

    # El aviso a un contacto es lo único que sale del espejo (simulado en la demo).
    ini_esp, fin_esp = centros[-1]
    ax.add_patch(FancyArrowPatch(((ini_esp + fin_esp) / 2 + 16, Y0), ((ini_esp + fin_esp) / 2 + 16, 1),
                                 arrowstyle="-|>", mutation_scale=20, lw=2.5, color=estilo.VERDE))
    ax.text((ini_esp + fin_esp) / 2 + 13, 4.5, "mensaje (simulado)", ha="right", va="center",
            fontsize=CUERPO, color=estilo.VERDE, fontweight="bold")
    estilo.guardar(fig, "arquitectura")


if __name__ == "__main__":
    main()
