"""Modelos regularizados con ventana móvil y, si existe, IPC de CABA."""
from datetime import date
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LassoCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)  # avisos repetidos del backtest

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "data" / "forecasts"
INICIO_TEST = "2022-01-01"

base = pd.read_csv(RAIZ / "data" / "processed" / "base_mensual.csv", parse_dates=["fecha"]).set_index("fecha")

# Variables del mes t (salen antes que el IPC) y sus rezagos; de la inflación, solo rezagos
X = {f"inflacion_l{k}": base["inflacion"].shift(k) for k in (1, 2, 3)}
for col in base.columns.drop("inflacion"):
    for k in (0, 1, 2):
        X[f"{col}_l{k}"] = base[col].shift(k)
# IPC de CABA (opcional): data/raw/ipcba.csv con columnas fecha,var_mensual
ARCHIVO_CABA = RAIZ / "data" / "raw" / "ipcba.csv"
if ARCHIVO_CABA.exists():
    caba = pd.read_csv(ARCHIVO_CABA, parse_dates=["fecha"]).set_index("fecha")["var_mensual"]
    for k in (0, 1):
        X[f"caba_l{k}"] = caba.reindex(base.index).shift(k)
    print("Usando IPC de CABA")
else:
    print("Sin IPC de CABA todavía")
VENTANAS = {"todo": None, "60m": 60, "48m": 48, "36m": 36}
X = pd.DataFrame(X).dropna()
y = base["inflacion"].reindex(X.index)

cv = TimeSeriesSplit(n_splits=5)
MODELOS = {
    "ridge": lambda: RidgeCV(alphas=np.logspace(-2, 3, 30), cv=cv),
    "lasso": lambda: LassoCV(cv=cv, max_iter=50000),
    "elasticnet": lambda: ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=cv, max_iter=50000),
    "huber": lambda: HuberRegressor(alpha=1.0, max_iter=5000),
}


def pronosticar(mes):
    antes = (X.index < mes) & y.notna()
    filas = []
    for ventana, n in VENTANAS.items():
        Xe, ye = X[antes], y[antes]
        if n:  # solo los últimos n meses
            Xe, ye = Xe.tail(n), ye.tail(n)
        for nombre, crear in MODELOS.items():
            modelo = make_pipeline(StandardScaler(), crear()).fit(Xe, ye)
            filas.append({"fecha_corte": ye.index[-1], "mes_objetivo": mes, "modelo": nombre, "ventana": ventana,
                          "pronostico": modelo.predict(X.loc[[mes]])[0]})
    return filas


sufijo = "_caba" if ARCHIVO_CABA.exists() else ""
bt = pd.DataFrame([{**f, "real": y[m]} for m in y.loc[INICIO_TEST:].dropna().index for f in pronosticar(m)])
bt.to_csv(SALIDA / f"backtest_ventanas{sufijo}.csv", index=False)
bt["error"] = bt["real"] - bt["pronostico"]

for desde in [INICIO_TEST, "2025-01-01"]:
    t = bt[bt["mes_objetivo"] >= desde]
    rmse = t.groupby(["modelo", "ventana"])["error"].apply(lambda e: np.sqrt((e**2).mean())).unstack()
    print(f"\nRMSE desde {desde[:7]} (filas: modelo, columnas: ventana)")
    print(rmse[list(VENTANAS)].round(2))

pendientes = y[y.isna()].index
if len(pendientes) == 0:
    print("\nSin nowcast todavía: falta el IPC de CABA del mes en curso.")
else:
    mes = pendientes[0]
    vivo = pd.DataFrame(pronosticar(mes))
    vivo.to_csv(SALIDA / f"vivo_ventanas{sufijo}_{date.today():%Y-%m-%d}.csv", index=False)
    print(f"\nNowcast para {mes:%Y-%m}")
    print(vivo.pivot(index="modelo", columns="ventana", values="pronostico")[list(VENTANAS)].round(2))
    if date.today() <= (mes + pd.offsets.MonthEnd(0)).date():
        print("Aviso: el mes no terminó, los datos del BCRA son parciales (preliminar).")
