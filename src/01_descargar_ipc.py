"""Descarga el IPC del INDEC, guarda el crudo con fecha y arma la serie nacional."""
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.indec.gob.ar/ftp/cuadros/economia/serie_ipc_divisiones.csv"
RAIZ = Path(__file__).resolve().parents[1]
CRUDO = RAIZ / "data" / "raw"
PROCESADO = RAIZ / "data" / "processed"
CRUDO.mkdir(parents=True, exist_ok=True)
PROCESADO.mkdir(parents=True, exist_ok=True)

# 1. Descargar y guardar una copia fechada (lo que se sabía ese día)
resp = requests.get(URL, timeout=60)
resp.raise_for_status()
(CRUDO / f"ipc_{date.today():%Y-%m-%d}.csv").write_bytes(resp.content)

# 2. Leer: Latin-1, separado por ';' y con coma decimal
df = pd.read_csv(StringIO(resp.content.decode("latin-1")), sep=";", decimal=",", dtype={"Codigo": str, "Periodo": str})

# 3. Quedarse con el nivel general nacional
ipc = df[(df["Codigo"] == "0") & (df["Region"] == "Nacional")].copy()
if ipc.empty:
    raise SystemExit(f"No encontré la serie. Columnas: {list(df.columns)}\n{df.head(10)}")

ipc["fecha"] = pd.to_datetime(ipc["Periodo"], format="%Y%m")
ipc["indice"] = pd.to_numeric(ipc["Indice_IPC"].astype(str).str.replace(",", "."), errors="coerce")
ipc = ipc[["fecha", "indice"]].dropna().sort_values("fecha")
ipc["var_mensual"] = ipc["indice"].pct_change() * 100

ipc.to_csv(PROCESADO / "ipc_nacional.csv", index=False)
print(ipc.tail(6).to_string(index=False))