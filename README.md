# Detección de somnolencia por vídeo en un espejo inteligente

![Demo del espejo con la persona p33 de UTA-RLDD: a la izquierda despierta, a la derecha con sueño. Solo se dibujan los puntos faciales sobre fondo oscuro, con los del EAR resaltados, y la interfaz del espejo pasa de calibrar a ventanas positivas, a preguntar y a avisar al contacto](docs/demo.gif)

*p33 despierta (izquierda) y con sueño (derecha), acelerado ×8; solo puntos faciales, sin ninguna imagen del vídeo. El vídeo original de UTA-RLDD no se incluye en el repositorio.*

Entornos Inteligentes · Práctica 3 · Trabajo 9 · Universidad de Alicante (curso 2026/27)

Servicio para un espejo inteligente que detecta señales de somnolencia o fatiga marcada
(cierres de ojos prolongados, ojos entornados, bostezos) a partir de puntos faciales,
procesando todo en local y sin guardar imágenes. Pensado para el cuidado de personas
mayores: no diagnostica, solo señala episodios y responde de forma escalonada.

## Cómo funciona

1. **Extracción:** MediaPipe Face Landmarker obtiene 478 puntos faciales en cada fotograma
   (submuestreado a 10 fps) y se calculan el EAR (apertura de los ojos), el MAR (apertura
   de la boca) y la pose de la cabeza. Del vídeo solo se conservan estos números.
2. **Ventanas:** cada vídeo se calibra con sus primeros 30 s y se divide en ventanas de
   60 s que avanzan de 15 en 15 s. De cada ventana se obtienen características como el
   PERCLOS (porcentaje del tiempo de la ventana con los ojos cerrados o entornados, es
   decir, con el EAR por debajo del 60 % de su nivel normal), la duración de los cierres,
   los bostezos o la inclinación de la cabeza.
3. **Modelos:** método base de umbrales, modelo clásico (Random Forest / XGBoost) y red
   recurrente GRU.
4. **Decisión suavizada:** el espejo solo avisa si hay 3 ventanas positivas seguidas.
5. **Evaluación:** validación cruzada por persona en 5 pliegues (ninguna persona está a la
   vez en entrenamiento y test), con F1, falsas alarmas por hora y latencia del aviso.
6. **Espejo:** demo con webcam que calibra, vigila y responde en tres niveles (registrar,
   preguntar a la persona y, sin respuesta, avisar a un contacto de confianza).

## Estructura

```
config.yaml              parámetros comunes (fps, ventanas, semilla...)
splits/folds.json        personas de cada pliegue
src/comun/
  indicadores.py         EAR, MAR y pose a partir de los puntos de MediaPipe
  ventanas.py            calibración, ventanas, características y secuencias
  particion.py           rondas de entrenamiento y test por persona
  metricas.py            métricas comunes y decisión suavizada
src/datos/extraer.py     vídeos -> CSV de indicadores (uno por vídeo)
src/modelos/
  baseline.py            método base de umbrales
  clasico.py             Random Forest y XGBoost
  gru.py                 red recurrente GRU
src/analisis/
  por_persona.py         métricas y figuras por persona
  robustez.py            robustez sin las personas con cambio de cámara (mismo test)
  semillas.py            GRU con varias semillas: media ± desviación y robustez
  curvas.py              curvas de sensibilidad frente a falsas alarmas
demo/
  webcam.py              indicadores en directo sobre la imagen
  espejo.py              el espejo completo con respuesta escalonada
  motor.py               lógica del espejo (se puede probar sin cámara)
  ajustar_umbrales.py    umbrales de la demo -> demo/umbrales.json
results/                 predicciones, tablas y figuras
data/                    vídeos (no se suben al repositorio)
features/                CSV de indicadores (no se suben al repositorio)
models/                  modelo de MediaPipe (no se sube al repositorio)
```

## Instalación

Probado con Python 3.11 en Linux.

```bash
git clone https://github.com/dgsolera-ai/p3-somnolencia.git
cd p3-somnolencia

conda create -n p3-somnolencia python=3.11 -y
conda activate p3-somnolencia
pip install mediapipe numpy pandas pyyaml scikit-learn xgboost matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

MediaPipe ya instala OpenCV (`opencv-contrib-python`); no hace falta instalar
`opencv-python` aparte. PyTorch solo se necesita para la GRU; la versión de CPU basta.

Modelo de puntos faciales de MediaPipe:

```bash
mkdir -p models
wget -O models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

## Datos

Se usa el **UTA Real-Life Drowsiness Dataset (UTA-RLDD)**: 60 personas que se grabaron
con su móvil o webcam en tres estados (alerta = 0, baja vigilancia = 5, somnolencia = 10),
unos 10 minutos por vídeo, divididas por los autores en 5 pliegues. Las etiquetas las
pusieron los propios participantes. Los modelos se entrenan con alerta frente a somnolencia.

- Web: https://sites.google.com/view/utarldd/home
- El dataset **no se redistribuye** en este repositorio. Se descarga desde la carpeta de
  Google Drive enlazada en la web oficial.

Usamos una parte de cada pliegue (`FoldN_partM.zip`, 5-6 personas cada una) y 5 personas
por pliegue, **25 en total**. En cada parte se descarta a la persona con el vídeo de peor
calidad o más distinta a la de sus otros dos (resolución o fps), para que el modelo no
pueda aprender la cámara en lugar de la somnolencia. La selección está en
`splits/folds.json`.

| Pliegue | Fichero | Personas | Descartada |
|---|---|---|---|
| 1 | `Fold1_part2.zip` | p07, p08, p09, p11, p12 | p10 (alerta a 320×568) |
| 2 | `Fold2_part1.zip` | p13, p14, p15, p16, p18 | p17 (somnolencia a 240×426) |
| 3 | `Fold3_part2.zip` | p31, p33, p34, p35, p36 | p32 (somnolencia partida en dos vídeos; fps dispares) |
| 4 | `Fold4_part1.zip` | p37, p38, p39, p40, p41 | ninguna (la parte solo trae 5) |
| 5 | `Fold5_part1.zip` | p50, p51, p52, p53, p54 | p49 (somnolencia partida y a 162×288) |

Los 75 vídeos se procesaron con la cara detectada en más del 99 % de los fotogramas.
Los casos con cierres de ojos extremos (p31 y p41 se duermen; p35 entorna los ojos sin
llegar a cerrarlos) se verificaron viendo los vídeos: son somnolencia real, no errores
de medida.

Para descargar los zips, hacerlo **de uno en uno** desde Google Drive (si se seleccionan
varios, Drive intenta recomprimirlos y falla). Después:

```bash
mkdir -p data
mv ~/Descargas/Fold1_part2.zip data/
unzip -tq data/Fold1_part2.zip          # comprobar que la descarga está completa
unzip -q data/Fold1_part2.zip -d data/
```

## Ejecución

Todo se lanza **desde la raíz del repositorio y como módulo** (`python -m ...`).

```bash
# 1. Indicadores faciales: un CSV por vídeo en features/ (~1 min por vídeo en CPU)
python -m src.datos.extraer --videos data/Fold1_part2 --pliegue 1 --personas p07 p08 p09 p11 p12
python -m src.datos.extraer --videos data/Fold2_part1 --pliegue 2 --personas p13 p14 p15 p16 p18
python -m src.datos.extraer --videos data/Fold3_part2 --pliegue 3 --personas p31 p33 p34 p35 p36
python -m src.datos.extraer --videos data/Fold4_part1 --pliegue 4 --personas p37 p38 p39 p40 p41
python -m src.datos.extraer --videos data/Fold5_part1 --pliegue 5 --personas p50 p51 p52 p53 p54

# 2. Modelos
python -m src.modelos.baseline
python -m src.modelos.clasico
for n in 42 43 44 45 46; do python -m src.modelos.gru --semilla $n; done   # ~6 min cada una

# 3. Robustez sin las personas con cambio de cámara entre vídeos (p08, p34, p41)
python -m src.modelos.baseline --excluir p08 p34 p41
python -m src.modelos.clasico --excluir p08 p34 p41
for n in 42 43 44 45 46; do python -m src.modelos.gru --semilla $n --excluir p08 p34 p41; done

# 4. Análisis
python -m src.analisis.robustez
python -m src.analisis.semillas
python -m src.analisis.curvas
python -m src.analisis.por_persona
```

Si la extracción se interrumpe, basta con volver a lanzar el mismo comando: los vídeos
ya procesados se saltan.

## Demo del espejo

```bash
python -m demo.webcam                    # indicadores en directo (Q para salir)
python -m demo.espejo --espera 20        # espejo completo (ESPACIO = "estoy bien")
python -m demo.espejo --csv features/p31_c10.csv --velocidad 50 --espera 3   # sin cámara
```

1. **Calibración:** durante los primeros 30 s la persona mira al espejo con normalidad.
2. **Nivel 0:** cada 15 s se evalúa la última ventana de 60 s con el método base.
3. **Nivel 1:** con 3 ventanas positivas seguidas, el espejo pregunta si la persona está bien.
4. **Nivel 2:** sin respuesta tras `--espera` segundos, se simula el aviso a un contacto de
   confianza (mensaje en consola; no se envía nada).

Si en una ventana se ve poca cara, el espejo se abstiene. No se guarda ninguna imagen.
Los umbrales de la demo (`demo/umbrales.json`) se ajustan con las 25 personas con
`python -m demo.ajustar_umbrales --max-fa 3`; sus cifras son optimistas porque se miden con
los mismos datos del ajuste. Las cifras de evaluación son las de la sección siguiente.

## Resultados

Validación cruzada por persona en 5 pliegues (25 personas). Media de los 5 pliegues con el
umbral 0,5 y 3 ventanas seguidas; la GRU, además, media ± desviación de 5 semillas.

| Modelo | F1 | Precisión | Sensibilidad | Falsas alarmas/h | Latencia |
|---|---|---|---|---|---|
| Método base | **0,75** ± 0,13 | 0,76 | **0,76** | 9,5 | **136 s** |
| Modelo clásico (RF / XGBoost) | 0,66 ± 0,21 | **0,82** | 0,62 | 6,1 | 168 s |
| GRU (5 semillas) | 0,50 ± 0,05 | 0,71 | 0,46 | 5,1 | 184 s |

- **La regla sencilla gana.** Con unas 1.500 ventanas de entrenamiento por ronda, ni el
  modelo clásico ni la GRU superan a dos umbrales sobre PERCLOS y duración del cierre.
- **Curvas de sensibilidad frente a falsas alarmas** (`results/figuras/curvas_sens_fa.png`):
  el modelo clásico queda por encima de la GRU en todo el rango y es el único que baja de
  4 falsas alarmas por hora conservando algo de sensibilidad. Las curvas son descriptivas:
  recorren umbrales sobre el propio test, así que no sirven para elegir el umbral.
- **Robustez:** sin p08, p34 y p41 y evaluando sobre las mismas 22 personas, el F1 cambia
  −0,02 (método base), +0,00 (clásico) y −0,04 ± 0,11 (GRU, 4 de 5 semillas empeoran).
  Ningún modelo muestra indicios de aprender la cámara.
- **Variabilidad de la GRU:** con la misma semilla, el F1 cambió de 0,49 a 0,59 entre dos
  ordenadores, y entre semillas va de 0,44 a 0,59. Una sola ejecución no es fiable.
- **Somnolencia evidente frente a sutil:** los modelos aciertan con las personas que tienen
  cierres largos y fallan con las que solo entornan los ojos (`results/por_persona.csv`).
- **Características más útiles** (Random Forest): duración media y máxima de los cierres,
  variabilidad del EAR y PERCLOS. La inclinación de la cabeza aporta poco: al dormirse, la
  cabeza puede caer hacia delante, hacia atrás o de lado.

| Fichero | Contenido |
|---|---|
| `results/preds_baseline.csv`, `preds_clasico.csv` | predicciones de cada modelo |
| `results/preds_rf.csv`, `preds_xgb.csv` | Random Forest y XGBoost por separado |
| `results/preds_gru_sN.csv` | GRU con la semilla N |
| `results/*_robusto*.csv`, `robustez.csv` | análisis de robustez |
| `results/gru_semillas.csv`, `gru_resumen.csv` | GRU por semilla y resumen entre semillas |
| `results/curvas.csv` | puntos de las curvas de sensibilidad frente a falsas alarmas |
| `results/importancia_clasico.csv` | importancia de cada característica |
| `results/por_persona.csv` | métricas de cada persona (método base y clásico) |
| `results/figuras/` | figuras para el póster |

Todos los ficheros de predicciones comparten formato: `persona, pliegue, clase,
ventana_ini_s, prob_somnolencia`, con una fila por ventana de test.

## Limitaciones

- **No hay personas mayores en los datos** (UTA-RLDD: adultos de 20 a 59 años, media 25),
  y la somnolencia es autoevaluada y etiquetada por vídeo completo, no por momento.
- **El EAR no distingue** ojos entornados por sueño de mirar hacia abajo.
- **Falsas alarmas:** incluso el mejor modelo da varias por hora; en un espejo doméstico
  habría que reducirlas más (por ejemplo, con más ventanas seguidas o aprendiendo de las
  respuestas de la persona).
- **La demo vuelve a preguntar** si la somnolencia continúa tras una confirmación o un
  aviso; un tiempo de silencio reduciría las molestias.

## Privacidad

El servicio procesa el vídeo en el propio dispositivo y solo conserva indicadores
numéricos (EAR, MAR, ángulos de la cabeza); ninguna imagen se guarda ni sale del espejo.
Aun así, los puntos faciales reducen la información personal pero no garantizan un
anonimato total.

## Referencias

- Ghoddoosian, R., Galib, M. y Athitsos, V. (2019). *A Realistic Dataset and Baseline
  Temporal Model for Early Drowsiness Detection*. CVPR Workshops.
  https://arxiv.org/abs/1904.07312
- Soukupová, T. y Čech, J. (2016). *Real-Time Eye Blink Detection using Facial
  Landmarks*. Computer Vision Winter Workshop.
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker

## Autores

- Dennis García Solera: datos, extracción de indicadores, método base, modelo clásico,
  análisis por persona, robustez y GRU con varias semillas.
- Paulino Sanchiz Martínez: modelo temporal (GRU), curvas de sensibilidad y demo del espejo.
