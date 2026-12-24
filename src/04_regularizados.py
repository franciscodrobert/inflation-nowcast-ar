"""Ridge, Lasso, ElasticNet y Huber con datos del BCRA y rezagos."""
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
    for nombre, crear in MODELOS.items():
        modelo = make_pipeline(StandardScaler(), crear()).fit(X[antes], y[antes])
        filas.append({"fecha_corte": y[antes].index[-1], "mes_objetivo": mes, "modelo": nombre,
                      "pronostico": modelo.predict(X.loc[[mes]])[0]})
    return filas


bt = pd.DataFrame([{**f, "real": y[m]} for m in y.loc[INICIO_TEST:].dropna().index for f in pronosticar(m)])
bt.to_csv(SALIDA / "backtest_regularizados.csv", index=False)

todo = pd.concat([bt, pd.read_csv(SALIDA / "backtest_benchmarks.csv", parse_dates=["mes_objetivo"])])
todo["error"] = todo["real"] - todo["pronostico"]
for desde in [INICIO_TEST, "2025-01-01"]:
    g = todo[todo["mes_objetivo"] >= desde].groupby("modelo")["error"]
    tabla = pd.DataFrame({"RMSE": g.apply(lambda e: np.sqrt((e**2).mean())), "MAE": g.apply(lambda e: e.abs().mean())})
    print(f"\nErrores desde {desde[:7]} (puntos porcentuales)")
    print(tabla.sort_values("RMSE").round(2))

# Nowcast del primer mes sin dato de IPC
mes = y[y.isna()].index[0]
vivo = pd.DataFrame(pronosticar(mes))
vivo.to_csv(SALIDA / f"vivo_regularizados_{date.today():%Y-%m-%d}.csv", index=False)
print(f"\nNowcast para {mes:%Y-%m}")
print(vivo[["modelo", "pronostico"]].round(2).to_string(index=False))
if date.today() <= (mes + pd.offsets.MonthEnd(0)).date():
    print("Aviso: el mes no terminó, los datos del BCRA son parciales (preliminar).")