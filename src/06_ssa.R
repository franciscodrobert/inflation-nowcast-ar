# SSA recurrente (Rssa), evaluado mes a mes recalculando la descomposición en cada fecha
library(Rssa)

ipc <- read.csv("data/processed/ipc_nacional.csv")
ipc$fecha <- as.Date(ipc$fecha)
ipc <- ipc[!is.na(ipc$var_mensual), ]
dir.create("data/forecasts", showWarnings = FALSE, recursive = TRUE)

pronosticar <- function(y, L, r) {
  s <- ssa(y, L = L)
  as.numeric(rforecast(s, groups = list(1:r), len = 1))[1]
}

grilla <- expand.grid(L = c(12, 24), r = 1:3)
test <- which(ipc$fecha >= as.Date("2022-01-01"))

filas <- list()
for (k in seq_len(nrow(grilla))) {
  L <- grilla$L[k]
  r <- grilla$r[k]
  for (i in test) {
    filas[[length(filas) + 1]] <- data.frame(
      fecha_corte = ipc$fecha[i - 1], mes_objetivo = ipc$fecha[i],
      modelo = sprintf("ssa_L%d_r%d", L, r),
      pronostico = pronosticar(ipc$var_mensual[1:(i - 1)], L, r),
      real = ipc$var_mensual[i])
  }
}
bt <- do.call(rbind, filas)
write.csv(bt, "data/forecasts/backtest_ssa.csv", row.names = FALSE)

rmse <- function(d) tapply((d$real - d$pronostico)^2, d$modelo, function(e) sqrt(mean(e)))
validacion <- rmse(bt[bt$mes_objetivo < as.Date("2025-01-01"), ])
prueba <- rmse(bt[bt$mes_objetivo >= as.Date("2025-01-01"), ])
tabla <- data.frame(RMSE_2022_2024 = round(validacion, 2), RMSE_desde_2025 = round(prueba, 2))
print(tabla[order(tabla$RMSE_2022_2024), ])

# La especificación se elige con 2022-2024 y se juzga con 2025 en adelante
mejor <- names(which.min(validacion))
cat("\nElegido:", mejor, "| RMSE desde 2025:", round(prueba[[mejor]], 2), "\n")

k <- which(sprintf("ssa_L%d_r%d", grilla$L, grilla$r) == mejor)
proximo <- seq(max(ipc$fecha), by = "month", length.out = 2)[2]
vivo <- data.frame(fecha_corte = max(ipc$fecha), mes_objetivo = proximo, modelo = mejor,
                   pronostico = pronosticar(ipc$var_mensual, grilla$L[k], grilla$r[k]))
write.csv(vivo, sprintf("data/forecasts/vivo_ssa_%s.csv", Sys.Date()), row.names = FALSE)
cat("Pronóstico para", format(proximo, "%Y-%m"), ":", round(vivo$pronostico, 2), "\n")