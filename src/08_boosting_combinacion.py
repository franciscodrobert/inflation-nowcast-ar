"""LightGBM, XGBoost y combinación de los modelos que usan el IPC de CABA."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

RAIZ = Path(__file__).resolve().parents[1]
FC = RAIZ / "data" / "forecasts"
INICIO_TEST = "2022-01-01"

base = pd.read_csv(RAIZ / "data" / "processed" / "base_mensual.csv", parse_dates=["fecha"]).set_index("fecha")
caba = pd.read_csv(RAIZ / "data" / "raw" / "ipcba.csv", parse_dates=["fecha"]).set_index("fecha")["var_mensual"]

# Mismas variables que en 05
X = {f"inflacion_l{k}": base["inflacion"].shift(k) for k in (1, 2, 3)}
for col in base.columns.drop("inflacion"):
    for k in (0, 1, 2):
        X[f"{col}_l{k}"] = base[col].shift(k)
for k in (0, 1):
    X[f"caba_l{k}"] = caba.reindex(base.index).shift(k)
X = pd.DataFrame(X).dropna()
y = base["inflacion"].reindex(X.index)

MODELOS = {
    "lightgbm": lambda: LGBMRegressor(n_estimators=300, learning_rate=0.03, max_depth=2, num_leaves=3,
                                      min_child_samples=5, reg_lambda=1.0, verbose=-1),
    "xgboost": lambda: XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=2,
                                    subsample=0.8, reg_lambda=1.0, random_state=1),
}


def pronosticar(mes):
    antes = (X.index < mes) & y.notna()
    return [{"mes_objetivo": mes, "modelo": n, "pronostico": float(f().fit(X[antes], y[antes]).predict(X.loc[[mes]])[0])}
            for n, f in MODELOS.items()]


meses = y.loc[INICIO_TEST:].dropna().index
boost = pd.DataFrame([{**f, "real": y[m]} for m in meses for f in pronosticar(m)])
boost.to_csv(FC / "backtest_boosting.csv", index=False)


def leer(archivo):
    return pd.read_csv(FC / archivo, parse_dates=["mes_objetivo"])


# Modelos a combinar: todos los que usan CABA (definido por la información, no por el resultado)
reg = leer("backtest_ventanas_caba.csv").query("ventana == 'todo'")
ari = leer("backtest_arima_bvar.csv").query("modelo in ['arimax_caba', 'arimax_todo']")
cols = ["mes_objetivo", "modelo", "pronostico", "real"]
miembros = pd.concat([reg[cols], ari[cols], boost[cols]])
P = miembros.pivot(index="mes_objetivo", columns="modelo", values="pronostico").dropna()
real = y.reindex(P.index)


def pesos(mes):
    """Inverso del error cuadrático medio de los 12 meses anteriores."""
    pasado = P[P.index < mes].tail(12)
    if pasado.empty:
        return pd.Series(1 / P.shape[1], index=P.columns)
    w = 1 / ((pasado.sub(real.reindex(pasado.index), axis=0)) ** 2).mean()
    return w / w.sum()


comb = pd.DataFrame({"comb_promedio": P.mean(axis=1),
                     "comb_mediana": P.median(axis=1),
                     "comb_inv_rmse": [(P.loc[m] * pesos(m)).sum() for m in P.index]})

# Tabla comparativa
naive = leer("backtest_benchmarks.csv").query("modelo == 'naive'").set_index("mes_objetivo")["pronostico"]
todos = pd.concat([P, comb, naive.rename("naive"), caba.rename("copiar_caba")], axis=1, sort=True).reindex(P.index)
errores = todos.sub(real, axis=0)
tabla = pd.DataFrame({
    "RMSE_desde_2022": np.sqrt((errores**2).mean()),
    "RMSE_desde_2025": np.sqrt((errores.loc["2025-01-01":] ** 2).mean()),
})
print(tabla.sort_values("RMSE_desde_2025").round(2))
comb.join(real.rename("real")).to_csv(FC / "backtest_combinacion.csv", index_label="mes_objetivo")

# Nowcast: necesita el dato de CABA del mes y haber corrido 05 y 07
pendientes = y[y.isna()].index
if len(pendientes) == 0:
    print("\nSin nowcast todavía: falta el IPC de CABA del mes en curso.")
else:
    mes = pendientes[0]
    vivos = [pd.DataFrame(pronosticar(mes))]
    for patron in ["vivo_ventanas_caba_*.csv", "vivo_arima_bvar_*.csv"]:
        archivos = sorted(FC.glob(patron))
        if archivos:
            v = pd.read_csv(archivos[-1], parse_dates=["mes_objetivo"])
            if "ventana" in v:
                v = v[v["ventana"] == "todo"]
            vivos.append(v[v["mes_objetivo"] == mes])
    vivo = pd.concat(vivos).set_index("modelo")["pronostico"]
    faltan = set(P.columns) - set(vivo.index)
    if faltan:
        print(f"\nFaltan pronósticos de {sorted(faltan)}: corré antes 05 y 07.")
    else:
        v = vivo[P.columns]
        salida = pd.Series({"comb_promedio": v.mean(), "comb_mediana": v.median(),
                            "comb_inv_rmse": (v * pesos(mes)).sum(), "minimo": v.min(), "maximo": v.max()})
        salida.to_csv(FC / f"vivo_combinacion_{date.today():%Y-%m-%d}.csv", header=["pronostico"])
        print(f"\nNowcast para {mes:%Y-%m}")
        print(salida.round(2).to_string())