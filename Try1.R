# Try 1 
# dCorSOBI_lastevrsionsimulation.R is the main source

# Import the functions form the file above
source("~/Desktop/Project_dCorr_BSS/dCorSOBI_lastversionsimulation.R")

set.seed(2026)

# Creation of a mixing matrix
p <- 2
A <- mixmat(p)


# Creation of two univariate independent signals
# We can use the function arima.sim() to generates univariates time series
# Examples below: ARMA(p,q)
# x <- arima.sim(n = 100, model = list(ar = c(a1, ..., ap), ma = c(b1,...,bq)))

s_ar1 <- arima.sim(model = list(ar = 0.7), n = 100) 
s_ma2 <- arima.sim(model = list(ma = c(0.5, -0.2)), n = 100)

# Aggregate the two signals into a bivariate time series (mts object)
S <- cbind(AR1 = s_ar1, MA2 = s_ma2)


# Plot the two univariate series, one per panel
# par(mfrow = c(2, 1))
# plot(S[, "AR1"], main = "AR(1), ar = 0.7", ylab = "AR1", col = "steelblue")
# plot(S[, "MA2"], main = "MA(2), ma = (0.5, -0.2)", ylab = "MA2", col = "darkorange")
# par(mfrow = c(1, 1))

# Same thing in one command (plot of an mts object)
plot(S, main = "Bivariate series S")

# Mix the two sources with the mixing matrix A: X_t = A s_t
# (row-wise on the n x p data matrix: X = S A^T, as in the main script)
X <- ts(S %*% t(A))
colnames(X) <- c("X1", "X2")

# Plot the mixed bivariate series
plot(X, main = "Mixed bivariate series X = S A^T")

# Demixing with SOBI with JADE
res_SOBI <- JADE::SOBI(X, k = 1:4)               # SOBI with lags 1, 2, 3, 4

W_hat <- coef(res_SOBI)                          # estimated unmixing matrix
S_hat <- JADE::bss.components(res_SOBI)          # estimated sources (mts)
print(A)
print(W_hat)


# Performance: Amari error (0 = perfect separation), JADE function
amari_SOBI <- JADE::amari.error(W_hat, A, standardize = TRUE)
cat("Amari error SOBI (lags 1:4):", amari_SOBI, "\n")

# Demixing with dCor (dCovICA from dCorSOBI_lastversionsimulation.R)
# Same idea as SOBI with lags 1:4, but the lagged autocovariances are replaced
# by lagged distance correlations between the components.

# 1. Whitening (function from the main file)
wh <- my_whitener(X, colMeans(X), cov(X))
Z <- wh$Z                                        # whitened data
W_white <- wh$whitening_matrix                   # Z = (X - mean) %*% t(W_white)

# 2. Optimization over the rotation (function from the main file)
#    transf = 1 -> distance correlation of the raw components (transf = 0 -> distance covariance)
res_dCor <- optimize_joint_dCovICA(Z, lags = 1:4, transf = 1)

# 3. Full unmixing matrix on the original data: rotation after whitening
W_hat_dCor <- res_dCor$W %*% W_white
S_hat_dCor <- ts(res_dCor$S)                     # estimated sources
print(W_hat_dCor)

# Performance: Amari error (function from the main file)
amari_dCor <- amari_error(W_hat_dCor, A, standardize = TRUE)
cat("Amari error dCor  (lags 1:4):", amari_dCor, "\n")


