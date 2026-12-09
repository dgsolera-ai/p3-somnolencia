"""Modelo temporal: GRU sobre la secuencia de indicadores de cada ventana de 60 s.

Sigue EXACTAMENTE el mismo protocolo que baseline.py y clasico.py:
  - mismas ventanas (secuencias_ventanas, solo clases 0 y 10),
  - mismas rondas por persona (rondas),
  - mismas métricas (evaluar_por_pliegue) y mismo formato de predicciones (guardar_preds).

Para cada pliegue de test:
  1. Del entrenamiento se separan 2 personas como validación interna (por persona, no por
     ventana). Sirven solo para la parada temprana. El pliegue de test no se mira nunca.
  2. Cada canal se normaliza con la media y la desviación de las personas de entrenamiento.
  3. Se entrena la GRU con Adam; se para si la pérdida de validación no mejora en 'paciencia'
     épocas y se conserva el mejor estado.
  4. Se predice la probabilidad de somnolencia en las ventanas de test.

Escribe results/preds_gru.csv (o results/preds_gru_robusto.csv si se usa --excluir).
Con --semilla N el nombre lleva la semilla: results/preds_gru_sN.csv / preds_gru_robusto_sN.csv.
Una sola ejecución de la GRU no es fiable (varía con la semilla y hasta con el ordenador):
para el póster se entrena con varias semillas y se resume con src/analisis/semillas.py.

Uso (desde la raíz del repositorio):
    python -m src.modelos.gru                       # ejecución completa
    python -m src.modelos.gru --epocas 2            # prueba rápida de humo
    python -m src.modelos.gru --excluir p08 p34 p41 # análisis de robustez
    python -m src.modelos.gru --semilla 43          # otra semilla
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.comun.metricas import evaluar_por_pliegue, guardar_preds
from src.comun.particion import rondas
from src.comun.ventanas import cargar_features, leer_config, secuencias_ventanas

META = ["persona", "pliegue", "clase", "ventana_ini_s"]
N_PERSONAS_VALIDACION = 2


class RedGRU(nn.Module):
    """GRU -> último estado oculto -> dropout -> capa lineal -> 1 logit."""

    def __init__(self, n_canales, unidades=64, capas=1, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(n_canales, unidades, num_layers=capas, batch_first=True,
                          dropout=dropout if capas > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.salida = nn.Linear(unidades, 1)

    def forward(self, x):
        _, oculto = self.gru(x)                 # oculto: (capas, lote, unidades)
        return self.salida(self.dropout(oculto[-1])).squeeze(-1)


def estadisticos(X):
    """Media y desviación por canal. Si un canal es casi constante (p. ej. cara_ok), std = 1."""
    plano = X.reshape(-1, X.shape[-1])
    media = plano.mean(axis=0)
    std = plano.std(axis=0)
    return media, np.where(std < 1e-3, 1.0, std)


def a_tensor(X, media, std):
    return torch.from_numpy(((X - media) / std).astype(np.float32))


def predecir(modelo, X, lote=256):
    modelo.eval()
    salidas = []
    with torch.no_grad():
        for i in range(0, len(X), lote):
            salidas.append(torch.sigmoid(modelo(X[i:i + lote])))
    return torch.cat(salidas).numpy()


def entrenar(X_fit, y_fit, X_val, y_val, args, semilla):
    """Entrena con parada temprana sobre la pérdida de la validación interna."""
    torch.manual_seed(semilla)
    modelo = RedGRU(X_fit.shape[-1], args.unidades, args.capas, args.dropout)
    positivos = float(y_fit.sum())
    peso = torch.tensor((len(y_fit) - positivos) / max(positivos, 1.0), dtype=torch.float32)
    criterio = nn.BCEWithLogitsLoss(pos_weight=peso)   # compensa el desequilibrio de clases
    optimizador = torch.optim.Adam(modelo.parameters(), lr=args.lr)
    cargador = DataLoader(TensorDataset(X_fit, y_fit), batch_size=32, shuffle=True,
                          generator=torch.Generator().manual_seed(semilla))

    mejor, mejor_estado, mejor_epoca, sin_mejora = float("inf"), None, 0, 0
    for epoca in range(1, args.epocas + 1):
        modelo.train()
        for xb, yb in cargador:
            optimizador.zero_grad()
            criterio(modelo(xb), yb).backward()
            optimizador.step()
        modelo.eval()
        with torch.no_grad():
            perdida_val = criterio(modelo(X_val), y_val).item()
        if perdida_val < mejor - 1e-4:
            mejor, mejor_epoca, sin_mejora = perdida_val, epoca, 0
            mejor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= args.paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    return modelo, mejor_epoca, mejor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--excluir", nargs="*", default=[], help="personas a quitar (análisis de robustez)")
    ap.add_argument("--paso", type=int, default=2, help="submuestreo temporal: 2 = 5 fps (más rápido en CPU)")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--unidades", type=int, default=64)
    ap.add_argument("--capas", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--semilla", type=int, help="por defecto, la de config.yaml")
    args = ap.parse_args()

    cfg = leer_config()
    semilla = cfg["semilla"] if args.semilla is None else args.semilla
    np.random.seed(semilla)
    torch.manual_seed(semilla)

    df = cargar_features()
    df = df[df["clase"].isin(cfg["clases_principal"])]
    if args.excluir:
        df = df[~df["persona"].isin(args.excluir)]
        print(f"Excluidas: {', '.join(args.excluir)}")
    meta, X = secuencias_ventanas(df, cfg)
    X = X[:, ::args.paso]
    y = (meta["clase"] == 10).to_numpy().astype(np.float32)
    print(f"{meta['persona'].nunique()} personas, {len(meta)} ventanas, "
          f"secuencias de {X.shape[1]} pasos x {X.shape[2]} canales")

    partes = []
    for pliegue, en_train, en_test in rondas(meta):
        inicio = time.time()
        personas_train = np.sort(meta.loc[en_train, "persona"].unique())
        rng = np.random.default_rng(semilla + pliegue)
        val_personas = rng.choice(personas_train, size=N_PERSONAS_VALIDACION, replace=False)
        es_val = en_train & meta["persona"].isin(val_personas).to_numpy()
        es_fit = en_train & ~es_val

        media, std = estadisticos(X[es_fit])       # solo con entrenamiento, nunca con test
        X_fit, X_val, X_test = (a_tensor(X[m], media, std) for m in (es_fit, es_val, en_test))
        y_fit, y_val = torch.from_numpy(y[es_fit]), torch.from_numpy(y[es_val])

        modelo, epoca, perdida = entrenar(X_fit, y_fit, X_val, y_val, args, semilla + pliegue)
        salida = meta.loc[en_test, META].copy()
        salida["prob_somnolencia"] = predecir(modelo, X_test)
        partes.append(salida)
        print(f"Pliegue {pliegue} de test: validación interna {', '.join(val_personas)}; "
              f"mejor época {epoca}, pérdida val {perdida:.3f}; {time.time() - inicio:.0f} s")

    preds = pd.concat(partes, ignore_index=True)
    nombre = "gru_robusto" if args.excluir else "gru"
    if args.semilla is not None:
        nombre += f"_s{args.semilla}"
    ruta = guardar_preds(preds, nombre)
    print(f"\nPredicciones guardadas en {ruta}\n")
    print(evaluar_por_pliegue(preds, cfg).to_string())


if __name__ == "__main__":
    main()
