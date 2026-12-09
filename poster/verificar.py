"""Revisión del póster (fase 4): cada número del PDF, su origen, tamaños de letra y solapes.

1. Extrae el texto de poster/poster.pdf y busca todos los números.
2. Cada número debe tener un origen: poster/cifras.py (results/ y features/), config.yaml,
   src/comun/ventanas.py, splits/folds.json o una cita bibliográfica. Lo que no lo tenga sale
   como SIN ORIGEN.
3. Recalcula aparte las cifras más delicadas (tiempo en aviso, medias evidente/sutil, matriz
   de confusión, ejemplo de p33) para comprobarlas por otro camino.
4. Mide en el HTML renderizado el tamaño de letra real de cada texto y de cada figura (pt a
   tamaño A2) y busca elementos que se salgan de su caja.

Uso (desde la raíz del repositorio, con el póster ya construido):
    python -m poster.verificar
"""
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

from poster.cifras import cifras
from poster.estilo import coma
from src.comun.metricas import decision_suavizada
from src.comun.particion import cargar_pliegues
from src.comun.ventanas import UMBRAL_OJO_CERRADO, leer_config

PDF = Path("poster/poster.pdf")
HTML = Path("poster/poster.html")


def origenes():
    """Valor (como aparece en el póster) -> lista de orígenes."""
    o = defaultdict(list)
    for nombre, valor in cifras().items():
        for v in {valor, valor.lstrip("+−"), valor.replace("−", "-")}:
            o[v].append(f"cifras.py · {nombre}")
    cfg = leer_config()
    for clave in ["fps_muestreo", "calibracion_s", "ventana_s", "paso_s", "ventanas_consecutivas"]:
        o[str(cfg[clave])].append(f"config.yaml · {clave}")
    o[coma(0.5, 1)].append("umbral de decisión por defecto, evaluar(umbral=0.5) en src/comun/metricas.py")
    o[str(int(UMBRAL_OJO_CERRADO * 100))].append("src/comun/ventanas.py · UMBRAL_OJO_CERRADO = 0.6")
    o[str(len(cargar_pliegues()))].append("splits/folds.json · número de pliegues")
    o[str(cfg["ventanas_consecutivas"] - 1)].append("ventanas_consecutivas − 1 (ventanas que no pueden avisar)")
    o["3"].append("personas con cambio de cámara excluidas: p08, p34, p41 (results/robustez.csv)")
    o["0"].append("nivel 0 de la respuesta del espejo (demo/)")
    o["1"].append("nivel 1 de la respuesta del espejo (demo/)")
    o["2"].append("nivel 2 de la respuesta del espejo (demo/)")
    o["0,1"].append("eje del cierre: valor mínimo CIERRE_MIN = 0.1 s en poster/fig_perclos.py")
    o["478"].append("MediaPipe Face Landmarker: 478 puntos (src/comun/indicadores.py, ref. [4])")
    o["80"].append("PERCLOS P80 original, ref. [3]")
    o["60"].append("UTA-RLDD: 60 personas, ref. [1] (README)")
    o["10"].append("UTA-RLDD: ~10 min por vídeo, ref. [1] (README)")
    o["20-59"].append("UTA-RLDD: edades de 20 a 59 años, ref. [1] (README)")
    for v in ["2026/27", "9", "3", "2019", "2016", "1998", "98-006", "4"]:
        o[v].append("cabecera / referencias (no es un resultado)")
    return o


def numeros_del_pdf():
    texto = subprocess.run(["pdftotext", "-layout", str(PDF), "-"], capture_output=True,
                           text=True, check=True).stdout
    texto = texto.replace("−", "−")
    # Quita lo que no son cifras del trabajo: subíndices u₁/u₂, «p33», URL y marcas [n].
    limpio = re.sub(r"\bp\d{2}\b|github\.com\S*|\[\d\]|FHWA-MCRT-", " ", texto)
    return texto, re.findall(r"[+−]?\d+(?:[.,/-]\d+)*", limpio)


def recalculos():
    """Las cifras más delicadas, recalculadas por un camino independiente de cifras.py."""
    cfg = leer_config()
    preds = pd.read_csv("results/preds_baseline.csv")
    sv = decision_suavizada(preds, 0.5, cfg["ventanas_consecutivas"])
    alerta = sv[sv["clase"] == 0]
    por_persona = alerta.groupby("persona")["aviso"].mean()
    print("\nTiempo en aviso en los vídeos de alerta (método base, tras 3 ventanas seguidas):")
    print(f"  media por persona de la fracción de ventanas con aviso: {100 * por_persona.mean():.2f} %"
          f"  ({len(por_persona)} personas)")
    print(f"  todas las ventanas de alerta juntas: {int(alerta['aviso'].sum())}/{len(alerta)}"
          f" = {100 * alerta['aviso'].mean():.2f} %  <- la cifra del póster")
    # Comprobación: el póster usa la cuenta conjunta, que es FP / (VN + FP) de la Fig. 3.
    t = pd.crosstab(sv["clase"], sv["aviso"])
    fp_vn = t.loc[0, 1] / (t.loc[0, 0] + t.loc[0, 1])
    en_poster = cifras()["pct_aviso_alerta"]
    assert coma(100 * fp_vn, 0) == coma(100 * alerta["aviso"].mean(), 0) == en_poster, \
        f"el tiempo en aviso del póster ({en_poster} %) no coincide con FP/(VN+FP) = {100 * fp_vn:.2f} %"
    print(f"  comprobado: {en_poster} % = FP / (VN + FP) de la Fig. 3 = {t.loc[0, 1]}/{t.loc[0].sum()}")

    pp = pd.read_csv("results/por_persona.csv")
    print("\nF1 medio por tipo de somnolencia (results/por_persona.csv; evidente = cierre máximo"
          " medio en clase 10 ≥ 1 s, src/analisis/por_persona.py):")
    for tipo, g in pp.groupby("tipo"):
        print(f"  {tipo:9} ({len(g)} personas): base {g['f1_baseline'].mean():.4f} ·"
              f" clásico {g['f1_clasico'].mean():.4f}")

    print("\nMatriz de confusión (ventanas de test, 5 pliegues juntos, tras 3 ventanas seguidas):")
    for modelo in ["baseline", "clasico"]:
        p = decision_suavizada(pd.read_csv(f"results/preds_{modelo}.csv"), 0.5, 3)
        t = pd.crosstab(p["clase"], p["aviso"])
        fila = t.div(t.sum(axis=1), axis=0)
        print(f"  {modelo:8} VN={t.loc[0, 0]} ({fila.loc[0, 0]:.0%}) FP={t.loc[0, 1]} ({fila.loc[0, 1]:.0%})"
              f" FN={t.loc[10, 0]} ({fila.loc[10, 0]:.0%}) VP={t.loc[10, 1]} ({fila.loc[10, 1]:.0%})")
    n_somn = sv.loc[sv["clase"] == 10, "persona"].nunique()
    print(f"  falsos negativos por diseño: (3 − 1) × {n_somn} vídeos de somnolencia = {2 * n_somn}")

    p33 = sv[sv["persona"] == "p33"].groupby("clase")["aviso"].mean()
    print(f"\nFig. 2 · p33: aviso en el {100 * p33[0]:.1f} % (alerta) y {100 * p33[10]:.1f} % (somnolencia)"
          " de las ventanas; umbrales del pliegue 3 en python -m poster.fig_perclos --persona p33")


def medir_html():
    with sync_playwright() as p:
        navegador = p.chromium.launch()
        pagina = navegador.new_page()
        pagina.goto(HTML.resolve().as_uri())
        pagina.wait_for_load_state("networkidle")
        r = pagina.evaluate("""() => {
          const pt = px => px * 72 / 96;               // CSS px -> pt (1 px = 1/96 in)
          const tam = {};
          const recorrer = n => {
            for (const h of n.childNodes) {
              if (h.nodeType === 3 && h.textContent.trim()) {
                const e = h.parentElement, s = getComputedStyle(e);
                const k = pt(parseFloat(s.fontSize)).toFixed(1);
                const clase = e.closest('.referencias') ? 'referencias' : e.closest('figcaption') ? 'pies de figura'
                  : e.closest('.nota') ? 'notas' : e.closest('h1') ? 'título' : e.closest('h2') ? 'títulos de sección'
                  : e.closest('.cabecera') ? 'cabecera' : e.closest('.qr') ? 'QR' : e.closest('.etiqueta') ? 'rótulos'
                  : e.closest('table') ? 'tabla' : 'cuerpo';
                (tam[clase] = tam[clase] || new Set()).add(k);
              } else if (h.nodeType === 1) recorrer(h);
            }
          };
          recorrer(document.body);
          const figuras = [...document.images].map(i => ({src: i.getAttribute('src'),
                 ancho_mm: (i.getBoundingClientRect().width * 25.4 / 96).toFixed(1)}));
          const desbordes = [...document.querySelectorAll('.pagina *')].filter(e =>
                 e.scrollHeight > e.clientHeight + 1 && getComputedStyle(e).overflow !== 'visible'
                 || e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0 && getComputedStyle(e).display !== 'inline')
                 .map(e => e.tagName + '.' + e.className);
          const pagina = document.querySelector('.pagina');
          return {tam: Object.fromEntries(Object.entries(tam).map(([k, v]) => [k, [...v].sort()])),
                  figuras, desbordes, pagina_mm: [pagina.scrollWidth * 25.4 / 96, pagina.scrollHeight * 25.4 / 96]};
        }""")
        navegador.close()
    return r


def main():
    texto, numeros = numeros_del_pdf()
    o = origenes()
    print(f"Números en el texto del PDF: {len(numeros)}\n")
    sin_origen = []
    for n in dict.fromkeys(numeros):
        fuentes = o.get(n) or o.get(n.lstrip("+−"))
        if fuentes:
            print(f"  {n:>8}  {' | '.join(dict.fromkeys(fuentes))}")
        else:
            sin_origen.append(n)
    print("\nSIN ORIGEN:", ", ".join(sin_origen) if sin_origen else "ninguno")

    recalculos()

    r = medir_html()
    print("\nTamaños de letra del texto del póster (pt, a tamaño A2):")
    for clase, tamanos in sorted(r["tam"].items()):
        print(f"  {clase:20} {', '.join(tamanos)}")
    print("\nFiguras (ancho en el póster; el texto de las figuras se dibuja a ≥ 16 pt a su ancho real):")
    for f in r["figuras"]:
        print(f"  {f['src']:28} {f['ancho_mm']} mm")
    print("\nElementos que se salen de su caja:", ", ".join(r["desbordes"]) or "ninguno")
    print(f"Página: {r['pagina_mm'][0]:.1f} × {r['pagina_mm'][1]:.1f} mm")


if __name__ == "__main__":
    main()
