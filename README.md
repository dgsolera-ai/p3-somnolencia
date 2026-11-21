# Detección de somnolencia por vídeo en un espejo inteligente

Entornos Inteligentes · Práctica 3 · Trabajo 9 · Universidad de Alicante (curso 2026/27)

Servicio para un espejo inteligente que detecta señales de somnolencia o fatiga marcada
(cierre ocular prolongado, bostezos y cabeceo) a partir de puntos faciales, procesando
todo en local y sin guardar imágenes. Pensado para el cuidado de personas mayores: no
diagnostica, solo señala episodios y tendencias.

## Cómo funciona

1. **Extracción:** MediaPipe Face Landmarker obtiene 478 puntos faciales en cada fotograma
   (submuestreado a 10 fps) y se calculan el EAR (apertura de los ojos), el MAR (apertura
   de la boca) y la pose de la cabeza. Del vídeo solo se conservan estos números.
2. **Ventanas:** cada vídeo se calibra con sus primeros 30 s y se divide en ventanas de
   60 s que avanzan de 15 en 15 s. De cada ventana se obtienen características como el
   PERCLOS (porcentaje del tiempo de la ventana en que los ojos están cerrados, es decir, 
   con el EAR por debajo del 60 % de su nivel normal), la duración de los cierres, los bostezos 
   o el cabeceo.
3. **Modelos:** método base de umbrales, modelo clásico (Random Forest / XGBoost) y red
   recurrente GRU.
4. **Decisión suavizada:** el espejo solo avisa si hay 3 ventanas positivas seguidas.
5. **Evaluación:** validación cruzada por persona (ninguna persona está a la vez en
   entrenamiento y test), con F1, falsas alarmas por hora y latencia del aviso.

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
  gru.py                 red recurrente GRU (pendiente)
src/analisis/
  por_persona.py         métricas y figuras por persona
demo/                    demo con webcam y respuesta del espejo (pendiente)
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
```

MediaPipe ya instala OpenCV (`opencv-contrib-python`); no hace falta instalar
`opencv-python` aparte.

Modelo de puntos faciales de MediaPipe:

```bash
mkdir -p models
wget -O models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

## Datos

Se usa el **UTA Real-Life Drowsiness Dataset (UTA-RLDD)**: 60 personas que se grabaron
con su móvil o webcam en tres estados (alerta = 0, baja vigilancia = 5, somnolencia = 10),
unos 10 minutos por vídeo, divididas por los autores en 5 pliegues. Las etiquetas las
pusieron los propios participantes.

- Web: https://sites.google.com/view/utarldd/home
- El dataset **no se redistribuye** en este repositorio. Se descarga desde la carpeta de
  Google Drive enlazada en la web oficial.

Usamos una parte de cada pliegue (`FoldN_partM.zip`, 6 personas cada una) y, de cada
parte, 5 personas. Se descarta a la persona con un vídeo de calidad muy distinta a la
de sus otros dos (resolución o fps), para que el modelo no pueda aprender la cámara en
lugar de la somnolencia. La selección está en `splits/folds.json`.

| Pliegue | Fichero | Personas |
|---|---|---|
| 1 | `Fold1_part2.zip` | p07, p08, p09, p11, p12 (se descarta p10) |
| 2 | `Fold2_part1.zip` | p13, p14, p15, p16, p18 (se descarta p17) |
| 3 | `Fold3_part2.zip` | pendiente |
| 4 | `Fold4_part1.zip` | pendiente |
| 5 | `Fold5_part1.zip` | pendiente |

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

# 2. Vistazo rápido a las características por clase (opcional)
python -m src.comun.ventanas

# 3. Modelos
python -m src.modelos.baseline
python -m src.modelos.clasico

# 4. Análisis por persona
python -m src.analisis.por_persona
```

Si la extracción se interrumpe, basta con volver a lanzar el mismo comando: los vídeos
ya procesados se saltan.

## Resultados

| Fichero | Contenido |
|---|---|
| `results/preds_baseline.csv` | predicciones del método base |
| `results/preds_clasico.csv` | predicciones del modelo clásico (elegido por validación interna) |
| `results/preds_rf.csv`, `results/preds_xgb.csv` | Random Forest y XGBoost por separado |
| `results/importancia_clasico.csv` | importancia de cada característica |
| `results/por_persona.csv` | métricas de cada persona con cada modelo |
| `results/figuras/` | figuras para el póster |

Todos los ficheros de predicciones comparten formato: `persona, pliegue, clase,
ventana_ini_s, prob_somnolencia`, con una fila por ventana de test.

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

- Dennios Garcia Solera : datos, extracción de indicadores, método base, modelo clásico y análisis.
- Paulino Sanchiz Martínez: modelo temporal (GRU), demo con webcam e integración en el espejo.