"""Benchmarks (Naive, AR, AR estacional) evaluados mes a mes con ventana expansiva."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg, ar_select_order

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "data" / "forecasts"
SALIDA.mkdir(parents=True, exist_ok=True)
INICIO_TEST = "2022-01-01"

ipc = pd.read_csv(RAIZ / "data" / "processed" / "ipc_nacional.csv", parse_dates=["fecha"])
y = ipc.set_index("fecha")["var_mensual"].dropna().asfreq("MS")


def naive(h):
    return h.iloc[-1]


def ar(h):
    orden = ar_select_order(h.values, maxlag=6, ic="bic").ar_lags or [1]
    return AutoReg(h.values, lags=orden).fit().forecast(1)[0]


def ar_estacional(h):
    return AutoReg(h.values, lags=[1, 12]).fit().forecast(1)[0]


MODELOS = {"naive": naive, "ar": ar, "ar_estacional": ar_estacional}


def pronosticar(historia, mes):
    return [
        {"fecha_corte": historia.index[-1], "mes_objetivo": mes, "modelo": nombre, "pronostico": f(historia)}
        for nombre, f in MODELOS.items()
    ]


# 1. Backtest: cada mes se pronostica usando solo los meses anteriores
filas = []
for mes in y.loc[INICIO_TEST:].index:
    for fila in pronosticar(y[y.index < mes], mes):
        filas.append({**fila, "real": y[mes]})
bt = pd.DataFrame(filas)
bt.to_csv(SALIDA / "backtest_benchmarks.csv", index=False)

bt["error"] = bt["real"] - bt["pronostico"]
for desde in [INICIO_TEST, "2025-01-01"]:
    g = bt[bt["mes_objetivo"] >= desde].groupby("modelo")["error"]
    tabla = pd.DataFrame({"RMSE": g.apply(lambda e: np.sqrt((e**2).mean())), "MAE": g.apply(lambda e: e.abs().mean())})
    print(f"\nErrores desde {desde[:7]} (puntos porcentuales)")
    print(tabla.sort_values("RMSE").round(2))

# 2. Pronóstico en vivo del próximo mes
proximo = y.index[-1] + pd.offsets.MonthBegin(1)
vivo = pd.DataFrame(pronosticar(y, proximo))
vivo.to_csv(SALIDA / f"vivo_benchmarks_{date.today():%Y-%m-%d}.csv", index=False)
print(f"\nPronóstico para {proximo:%Y-%m}")
print(vivo[["modelo", "pronostico"]].round(2).to_string(index=False))