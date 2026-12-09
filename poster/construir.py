"""Construye el póster: rellena la plantilla con las cifras, genera el QR y lo pasa a PDF A2.

Pasos:
  1. poster/cifras.py calcula todas las cifras desde results/ y features/.
  2. Se rellenan los marcadores $nombre de poster/plantilla.html -> poster/poster.html.
  3. Chromium (Playwright) imprime poster/poster.pdf a 420 × 594 mm y avisa si algún bloque
     se sale de su sitio (texto cortado).

Las figuras se generan antes con python -m poster.fig_* (están en poster/figuras/).

Uso (desde la raíz del repositorio):
    python -m poster.construir
"""
from pathlib import Path
from string import Template

import argparse

import qrcode
import argparse

import qrcode.image.svg
from playwright.sync_api import sync_playwright

from poster.cifras import cifras

CARPETA = Path("poster")
REPOSITORIO = "https://github.com/dgsolera-ai/p3-somnolencia"


def generar_qr():
    imagen = qrcode.make(REPOSITORIO, image_factory=qrcode.image.svg.SvgPathImage, border=1)
    imagen.save(CARPETA / "figuras" / "qr.svg")


def comprobar(pagina):
    """Bloques cuyo contenido no cabe (se cortaría al imprimir)."""
    return pagina.evaluate("""() => [...document.querySelectorAll('.pagina, .columna')]
        .filter(e => e.scrollHeight > e.clientHeight + 1)
        .map(e => `${e.className}: sobran ${((e.scrollHeight - e.clientHeight) * 25.4 / 96).toFixed(0)} mm`)""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--plantilla", default="plantilla.html")
    ap.add_argument("--salida", default="poster", help="nombre de los ficheros .html y .pdf")
    ap.add_argument("--acento", default="#d8b4fe", help="color de acento (plantillas que lo usan)")
    args = ap.parse_args()

    generar_qr()
    plantilla = Template((CARPETA / args.plantilla).read_text(encoding="utf-8"))
    html = plantilla.substitute(cifras(), acento=args.acento)
    destino = CARPETA / f"{args.salida}.html"
    destino.write_text(html, encoding="utf-8")

    with sync_playwright() as p:
        navegador = p.chromium.launch()
        pagina = navegador.new_page()
        pagina.goto(destino.resolve().as_uri())
        pagina.wait_for_load_state("networkidle")
        problemas = comprobar(pagina)
        pagina.pdf(path=str(CARPETA / f"{args.salida}.pdf"), width="420mm", height="594mm",
                   print_background=True, margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        navegador.close()

    print(f"Guardado {CARPETA / args.salida}.pdf")
    for problema in problemas:
        print("Aviso, no cabe:", problema)


if __name__ == "__main__":
    main()
