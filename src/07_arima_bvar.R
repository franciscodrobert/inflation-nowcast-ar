# SARIMA, ARIMAX y BVAR, evaluados mes a mes con ventana expansiva
suppressPackageStartupMessages({
  library(forecast)
  library(BVAR)
})
set.seed(123)

base <- read.csv("data/processed/base_mensual.csv")
caba <- read.csv("data/raw/ipcba.csv")
base$fecha <- as.Date(base$fecha)
caba$fecha <- as.Date(caba$fecha)
base$caba <- caba$var_mensual[match(base$fecha, caba$fecha)]
base <- base[base$fecha >= as.Date("2017-01-01"), ]

# Variables externas de cada ARIMAX (datos del mismo mes que se pronostica)
ARIMAX <- list(
  arimax_caba = "caba",
  arimax_bcra = c("tc_mayorista", "base_monetaria", "badlar"),
  arimax_todo = c("caba", "tc_mayorista", "base_monetaria", "badlar")
)
VARS_BVAR <- c("inflacion", "tc_mayorista", "base_monetaria", "badlar")

# Pronostica la fila i usando las filas anteriores
pronosticar <- function(i) {
  h <- base[1:(i - 1), ]
  y <- ts(h$inflacion, start = c(2017, 1), frequency = 12)
  out <- c(sarima = as.numeric(forecast(auto.arima(y), h = 1)$mean))

  for (nombre in names(ARIMAX)) {
    cols <- ARIMAX[[nombre]]
    nuevo <- as.matrix(base[i, cols, drop = FALSE])
    if (anyNA(nuevo)) next  # falta algún dato del mes
    ajuste <- auto.arima(y, xreg = as.matrix(h[, cols, drop = FALSE]))
    out[nombre] <- as.numeric(forecast(ajuste, xreg = nuevo)$mean)
  }

  # BVAR: solo usa información hasta el mes anterior
  fit <- bvar(h[, VARS_BVAR], lags = 2, n_draw = 6000, n_burn = 2000,
              priors = bv_priors(mn = bv_mn(b = 0)), verbose = FALSE)
  pr <- predict(fit, horizon = 1)
  out["bvar"] <- median(pr$fcast[, 1, 1])

  data.frame(fecha_corte = base$fecha[i - 1], mes_objetivo = base$fecha[i],
             modelo = names(out), pronostico = unname(out))
}

test <- which(base$fecha >= as.Date("2022-01-01") & !is.na(base$inflacion))
filas <- list()
for (i in test) {
  cat("\rEvaluando", format(base$fecha[i], "%Y-%m"))
  filas[[length(filas) + 1]] <- cbind(pronosticar(i), real = base$inflacion[i])
}
bt <- do.call(rbind, filas)
write.csv(bt, "data/forecasts/backtest_arima_bvar.csv", row.names = FALSE)

naive <- read.csv("data/forecasts/backtest_benchmarks.csv")
naive <- naive[naive$modelo == "naive", names(bt)]
naive$mes_objetivo <- as.Date(naive$mes_objetivo)
todo <- rbind(bt[, c("mes_objetivo", "modelo", "pronostico", "real")],
              naive[, c("mes_objetivo", "modelo", "pronostico", "real")])

rmse <- function(d) tapply((d$real - d$pronostico)^2, d$modelo, function(e) sqrt(mean(e)))
a <- rmse(todo)
b <- rmse(todo[todo$mes_objetivo >= as.Date("2025-01-01"), ])
tabla <- data.frame(RMSE_desde_2022 = round(a, 2), RMSE_desde_2025 = round(b[names(a)], 2))
cat("\n\n")
print(tabla[order(tabla$RMSE_desde_2025), ])

pendiente <- which(is.na(base$inflacion))
if (length(pendiente) > 0) {
  vivo <- pronosticar(pendiente[1])
  write.csv(vivo, sprintf("data/forecasts/vivo_arima_bvar_%s.csv", Sys.Date()), row.names = FALSE)
  cat("\nNowcast (preliminar si el mes no terminó)\n")
  print(vivo[, c("mes_objetivo", "modelo", "pronostico")], row.names = FALSE, digits = 3)
}
