"""Baja series del BCRA (API v4.0) y arma la base mensual junto con el IPC."""
from datetime import date
from pathlib import Path

import pandas as pd
import requests

API = "https://api.bcra.gob.ar/estadisticas/v4.0/monetarias"
RAIZ = Path(__file__).resolve().parents[1]
CRUDO = RAIZ / "data" / "raw" / "bcra"
PROCESADO = RAIZ / "data" / "processed"
CRUDO.mkdir(parents=True, exist_ok=True)

# idVariable: (nombre, transformación). Verificar las descripciones que imprime el script.
SERIES = {
    1: ("reservas", "var"),
    5: ("tc_mayorista", "var"),
    7: ("badlar", "nivel"),
    15: ("base_monetaria", "var"),
    16: ("circulacion", "var"),
}


def pedir(url, **params):
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()["results"]


def serie(id_variable):
    filas, offset = [], 0
    while True:
        res = pedir(f"{API}/{id_variable}", desde="2016-12-01", hasta=f"{date.today()}", limit=3000, offset=offset)
        detalle = res[0]["detalle"] if res else []
        filas += detalle
        if len(detalle) < 3000:
            break
        offset += 3000
    df = pd.DataFrame(filas)
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df.sort_values("fecha")


# Catálogo, para elegir más variables después
catalogo = pd.DataFrame(pedir(API, limit=3000))
catalogo.to_csv(CRUDO / "catalogo.csv", index=False)

mensual = {}
for i, (nombre, transf) in SERIES.items():
    print(i, nombre, "->", catalogo.loc[catalogo["idVariable"] == i, "descripcion"].iloc[0])
    df = serie(i)
    df.to_csv(CRUDO / f"{nombre}_{date.today()}.csv", index=False)
    m = df.set_index("fecha")["valor"].resample("MS").mean()  # promedio mensual
    mensual[nombre] = m if transf == "nivel" else m.pct_change(fill_method=None) * 100

ipc = pd.read_csv(PROCESADO / "ipc_nacional.csv", parse_dates=["fecha"]).set_index("fecha")
base = pd.DataFrame(mensual).join(ipc["var_mensual"].rename("inflacion"), how="left")
base.to_csv(PROCESADO / "base_mensual.csv", index_label="fecha")
print(base.tail(6).round(2).to_string())