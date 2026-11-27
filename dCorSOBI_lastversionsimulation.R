# =============================================================================
# dCorSOBI_lastversionsimulation.R
#
# R translation of dCorSOBI_lastversionsimulation.py
#
# Python -> R equivalents used in this file:
#   numpy / math                     -> base R
#   scipy.optimize.minimize(COBYQA)  -> minqa::bobyqa   (p >= 3, i.e. >= 2 angles)
#                                       stats::optimize (p = 2, i.e. 1 angle;
#                                       bobyqa needs at least 2 parameters)
#   dcor.distance_covariance         -> sqrt(energy::dcov2d(x, y, type = "V"))
#   dcor.distance_correlation        -> sqrt(energy::dcor2d(x, y, type = "V"))
#   sklearn FastICA(fun = "exp")     -> fastICA::fastICA(fun = "exp")
#   robpy FastMCD                    -> robustbase::covMcd   (imported, not used)
#   statsmodels ArmaProcess          -> stats::arima.sim     (base R)
#   statsmodels plot_acf             -> stats::acf           (base R)
#   scipy.stats t, expon             -> rt / rexp            (base R)
#   matplotlib                       -> base R graphics
#   pandas DataFrame / to_csv        -> data.frame / write.csv
#   rpy2 calls to JADE, tsBSS, fGarch, stats -> called directly
#
# NOTE: the code below is a line-by-line translation. Results will be close
# to, but not numerically identical with, the Python version (different
# random number generators, optimizer and FastICA implementation).
# =============================================================================


# -----------------------------------------------------------------------------
# Packages: install the missing ones (all are on CRAN), then load them
# -----------------------------------------------------------------------------

required_packages <- c(
  "energy",     # distance covariance / correlation (Python: dcor)
  "minqa",      # bobyqa optimizer (Python: scipy.optimize COBYQA)
  "fastICA",    # FastICA (Python: sklearn.decomposition.FastICA)
  "JADE",       # SOBI, amari.error
  "tsBSS",      # gFOBI, gJADE
  "fGarch",     # garchSpec, garchSim
  "robustbase"  # covMcd (Python: robpy FastMCD) - not used in the simulation
)

missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  install.packages(missing_packages, repos = "https://cloud.r-project.org")
}

library(energy)
library(minqa)
library(fastICA)
library(JADE)
library(tsBSS)
library(fGarch)
library(robustbase)


# -----------------------------------------------------------------------------
# Whitening
# -----------------------------------------------------------------------------

my_whitener <- function(X, center, scatter) {
  # Whitens the data given a center and a scatter estimator.
  #
  # Args:
  #   X       (matrix): the input data (n x p)
  #   center  (vector): the center estimate (length p)
  #   scatter (matrix): the scatter estimate (p x p)
  #
  # Returns: a list with
  #   whitening_matrix: the whitening matrix (p x p, already transposed as in Python)
  #   Z:                the whitened data (n x p)

  # eigen() for symmetric matrices already returns eigenvalues in
  # decreasing order (numpy.linalg.eigh returns them increasing, which is
  # why the Python code reverses them).
  eig <- eigen(scatter, symmetric = TRUE)
  eigvals <- eig$values
  eigvecs <- eig$vectors

  whitening_matrix <- eigvecs %*% diag(1.0 / sqrt(eigvals), nrow = length(eigvals))
  X_c <- sweep(X, 2, center, "-")
  Z <- X_c %*% whitening_matrix

  list(whitening_matrix = t(whitening_matrix), Z = Z)
}


# -----------------------------------------------------------------------------
# Givens rotations / angle parametrisation of orthogonal matrices
# -----------------------------------------------------------------------------

theta_to_W <- function(theta) {
  # Calculate the p x p orthogonal matrix W from p(p-1)/2 angles
  #
  # Args:
  #   theta (vector): vector of p(p-1)/2 angles
  #
  # Returns:
  #   matrix: the corresponding orthogonal matrix W
  #
  # References:
  #   [theta2W in the R-package steadyICA]
  #   Matteson, D. S., & Tsay, R. S. (2017). Independent component analysis via
  #   distance covariance.

  p <- (1.0 + sqrt(1.0 + 8 * length(theta))) / 2.0
  if (p - floor(p) != 0) {
    stop("theta must have length: p(p-1)/2 to turn it into an orthogonal matrix W")
  }
  p <- floor(p)
  W <- diag(p)
  index <- 1
  for (i in seq_len(p - 1)) {
    for (j in (i + 1):p) {
      Q <- givens_rotation(theta[index], p, c(j, i))
      W <- Q %*% W
      index <- index + 1
    }
  }

  W
}


W_to_theta <- function(W) {
  # Given a p x p orthogonal matrix W, calculates the p(p-1)/2 angles
  # parametrising it
  #
  # Args:
  #   W (matrix): the orthogonal matrix W
  #
  # Returns:
  #   vector: the p(p-1)/2 angles
  #
  # References:
  #   [W2theta in the R-package steadyICA]
  #   Matteson, D. S., & Tsay, R. S. (2017). Independent component analysis via
  #   distance covariance.

  W <- t(W)
  p <- ncol(W)
  thetas <- numeric(p * (p - 1) / 2)
  index <- 1
  for (i in seq_len(p - 1)) {
    for (j in (i + 1):p) {
      angle <- atan2(W[j, i], W[i, i])
      Q <- givens_rotation(angle, p, c(j, i))
      W <- Q %*% W
      thetas[index] <- angle
      index <- index + 1
    }
  }

  thetas
}


givens_rotation <- function(angle, p, index) {
  # Given an angle, this function computes the corresponding Givens rotation
  # matrix
  #
  # Args:
  #   angle (numeric): the angle
  #   p     (integer): the dimension of the plane
  #   index (integer vector of length 2): indices of the axes for the rotation
  #         (1-based in R, 0-based in Python)
  #
  # Returns:
  #   matrix: the Givens rotation matrix
  #
  # References:
  #   Matteson, D. S., & Tsay, R. S. (2017). Independent component analysis via
  #   distance covariance.

  Q <- diag(p)
  c <- cos(angle)
  s <- sin(angle)
  Q[index[1], index[1]] <- c
  Q[index[2], index[2]] <- c
  Q[index[1], index[2]] <- -s
  Q[index[2], index[1]] <- s
  Q
}


# -----------------------------------------------------------------------------
# dCovICA objective and optimisation
# -----------------------------------------------------------------------------

# Equivalents of dcor.distance_covariance / dcor.distance_correlation for
# univariate samples (V-statistics, not squared). energy::dcov2d and
# energy::dcor2d use the fast O(n log n) algorithm but return the SQUARED
# values, hence the sqrt().
distance_covariance <- function(x, y) {
  sqrt(max(energy::dcov2d(x, y, type = "V"), 0))
}

distance_correlation <- function(x, y) {
  sqrt(max(energy::dcor2d(x, y, type = "V"), 0))
}


objective_joint_dCovICA <- function(thetas, Z, lags, transf) {
  # The objective function for the joint RICA/dCovICA minimization.
  #
  # Args:
  #   thetas (vector):  the angles theta
  #   Z      (matrix):  the whitened input data (n x p)
  #   lags   (integer vector): the lags k used in the objective
  #   transf (numeric): power transformation sign(x)|x|^transf; if 0, the
  #                     distance covariance of the raw series is used instead
  #
  # Returns:
  #   numeric: the objective value
  #
  # References:
  #   Matteson & Tsay (2017) Independent Component Analysis via Distance Covariance

  n <- nrow(Z)
  p <- ncol(Z)
  W_matrix <- theta_to_W(thetas)
  S <- Z %*% t(W_matrix)

  md <- 0

  # Python S[k:, i]   -> R S[(k + 1):n, i]
  # Python S[:n-k, j] -> R S[1:(n - k), j]
  if (transf != 0) {
    for (i in seq_len(p)) {
      for (j in seq_len(p)) {
        if (i != j) {
          md <- md + sum(vapply(lags, function(k) {
            x <- S[(k + 1):n, i]
            y <- S[1:(n - k), j]
            distance_correlation(
              sign(x) * abs(x)^transf,
              sign(y) * abs(y)^transf
            )
          }, numeric(1)))
        }
      }
    }
  } else {
    for (i in seq_len(p)) {
      for (j in seq_len(p)) {
        if (i != j) {
          md <- md + sum(vapply(lags, function(k) {
            distance_covariance(S[(k + 1):n, i], S[1:(n - k), j])
          }, numeric(1)))
        }
      }
    }
  }

  md
}


optimize_joint_dCovICA <- function(Z, lags, transf = 0) {
  # Calculates the joint RICA/dCovICA solution
  #
  # Args:
  #   Z      (matrix): whitened input data (n x p)
  #   lags   (integer vector): the lags k used in the objective
  #   transf (numeric): see objective_joint_dCovICA. Defaults to 0.
  #
  # Returns: a list with
  #   W: the retrieved separating matrix W
  #   S: the retrieved independent components S
  #
  # References:
  #   Matteson & Tsay (2017) Independent Component Analysis via Distance Covariance
  #
  # Optimizer: Python uses scipy COBYQA with bounds [-pi, pi], x0 = 0,
  # f_target = 1e-6 and final_tr_radius = 0.002. R has no COBYQA, so:
  #   - 2 or more angles: minqa::bobyqa (Powell's bounded trust-region method,
  #     same family as COBYQA), x0 = 0, final trust radius rhoend = 0.002.
  #     bobyqa has no f_target option.
  #   - 1 angle (p = 2): bobyqa does not accept a single parameter, so
  #     stats::optimize (Brent) is used on [-pi, pi] with tolerance 0.002.

  p <- ncol(Z)
  n_angles <- p * (p - 1) / 2

  fn <- function(theta) objective_joint_dCovICA(theta, Z, lags, transf)

  if (n_angles == 1) {
    res <- stats::optimize(fn, interval = c(-pi, pi), tol = 0.002)
    theta_hat <- res$minimum
  } else {
    theta0 <- rep(0, n_angles)
    res <- minqa::bobyqa(
      par = theta0,
      fn = fn,
      lower = rep(-pi, n_angles),
      upper = rep(pi, n_angles),
      control = list(rhoend = 0.002)
    )
    theta_hat <- res$par
  }

  W <- theta_to_W(theta_hat)

  list(W = W, S = Z %*% t(W))
}


# -----------------------------------------------------------------------------
# Amari error
# -----------------------------------------------------------------------------

amari_error <- function(W_hat, M, standardize = FALSE) {
  # Calculates the Amari error for an ICA analysis.
  # Is similar to the function amari.error in the R-package JADE.
  #
  # Args:
  #   W_hat       (matrix):  the estimated demixing matrix W
  #   M           (matrix):  the true mixing matrix M
  #   standardize (logical): whether M and W_hat need to be standardized.
  #                          Defaults to FALSE.
  #
  # Returns:
  #   numeric: the Amari error
  #
  # References:
  #   [amari.error in R-package JADE]
  #   Amari, Cichocki, & Yang (1996) A new learning algorithm for blind signal
  #     separation
  #   Nordhausen, Ollila & Oja (2011) On the Performance Indices of ICA and
  #     Blind Source Separation

  sign_max <- function(x) {
    if (max(x) == max(abs(x))) 1 else -1
  }

  standard_B <- function(B) {
    # Based on .standard.B in the R-package JADE

    B_norm <- sqrt(rowSums(B^2))

    B_r <- B / B_norm                      # divides row i by B_norm[i]

    row_signs <- apply(B_r, 1, sign_max)

    B_sr <- B_r * row_signs                # multiplies row i by row_signs[i]

    row_order <- apply(B_sr, 1, max)

    B_osr <- B_sr[rev(order(row_order)), , drop = FALSE]  # decreasing order

    B_osr
  }

  if (standardize) {
    W_hat <- standard_B(W_hat)
    M <- solve(standard_B(solve(M)))
  }

  G_abs <- abs(W_hat %*% M)

  k <- nrow(W_hat)
  row_max <- apply(G_abs, 1, max)
  col_max <- apply(G_abs, 2, max)

  E_1 <- sweep(G_abs, 1, row_max, "/")
  E_2 <- sweep(G_abs, 2, col_max, "/")

  error <- 1 / (2 * k * (k - 1)) *
    (sum(rowSums(E_1) - 1) + sum(colSums(E_2) - 1))

  error
}


# -----------------------------------------------------------------------------
# Random sources and mixing matrices
# -----------------------------------------------------------------------------

rjordan <- function(letter, n) {
  # Generates standardized samples from the 18 distributions in The Elements
  # of Statistical Learning on p569
  #
  # Args:
  #   letter (character): letter from "a" to "r" specifying the distribution
  #   n      (integer):   sample size
  #   (Python's rng argument is not needed: R uses the global RNG, control it
  #    with set.seed())
  #
  # Returns:
  #   vector: the sample
  #
  # References:
  #   Hastie, Tibshirani & Friedman (2009) The Elements of Statistical Learning
  #   (2nd edition)

  rmix_dexp <- function(n, means = 0) {
    x <- log(runif(n))

    x <- x * sample(c(-1, 1), size = n, replace = TRUE)

    if (length(means) > 1) {
      xmeans <- sample(means, size = n, replace = TRUE)
    } else {
      xmeans <- means[1]
    }

    x + xmeans
  }

  r_gaussmix <- function(n, means, prior = NULL) {
    if (is.null(prior)) {
      prior <- rep(1, length(means)) / length(means)
    }

    x_bar <- sum(means * prior)
    x_var <- 1 + sum(prior * ((means - x_bar)^2))
    x_sd <- sqrt(x_var)

    n_j <- as.vector(rmultinom(1, size = n, prob = prior))

    x <- unlist(lapply(seq_along(means), function(i) {
      rnorm(n_j[i], mean = means[i], sd = 1)
    }))

    # random permutation (Python: rng.choice(..., replace=False))
    z <- (x - x_bar) / x_sd
    z[sample.int(length(z))]
  }

  switch(letter,
    "a" = rt(n, df = 3) / sqrt(3),
    "b" = rmix_dexp(n) / sqrt(2),
    "c" = (runif(n) - 0.5) * sqrt(12),
    "d" = rt(n, df = 5) / sqrt(5 / 3),
    "e" = -log(runif(n)) - 1,
    "f" = rmix_dexp(n, c(-3, 3)) / sqrt(3^2 + 2),
    "g" = r_gaussmix(n, c(-2.5, 2.5)),
    "h" = r_gaussmix(n, c(-1.2, 1.2)),
    "i" = r_gaussmix(n, c(-1, 1)),
    "j" = r_gaussmix(n, c(-2.5, 2.5), c(0.75, 0.25)),
    "k" = r_gaussmix(n, c(-1.7, 1.7), c(0.75, 0.25)),
    "l" = r_gaussmix(n, c(-1.2, 1.2), c(0.75, 0.25)),
    "m" = r_gaussmix(n, c(-6, -2, 2, 6), c(0.15, 0.35, 0.35, 0.15)),
    "n" = r_gaussmix(n, c(-4, -1, 1, 4), c(0.15, 0.35, 0.35, 0.15)),
    "o" = r_gaussmix(n, c(-3, -0.8, 0.8, 3), c(0.2, 0.3, 0.3, 0.2)),
    "p" = r_gaussmix(n, c(-6, -2, 1, 5), c(0.2, 0.2, 0.45, 0.15)),
    "q" = r_gaussmix(n, c(-4, -1, 1, 4), c(0.1, 0.35, 0.4, 0.15)),
    "r" = r_gaussmix(n, c(-3, -1, 0.8, 3.5), c(0.1, 0.35, 0.4, 0.15)),
    stop("letter must be one of the 18 letters a-r")
  )
}


mixmat <- function(p) {
  # Generates a p x p random matrix with singular values between 1 and 2
  #
  # Args:
  #   p (integer): dimension for the mixing matrix
  #   (Python's rng argument is not needed: use set.seed())
  #
  # Returns:
  #   matrix: the mixing matrix
  #
  # References:
  #   see mixmat in R-package ProDenICA

  A <- matrix(rnorm(p * p), nrow = p, ncol = p)
  sv <- svd(A)                     # A = U diag(d) t(V); numpy returns Vh = t(V)
  D <- runif(p) + 1
  M <- sv$u %*% diag(D, nrow = p) %*% t(sv$v)

  M
}


# =============================================================================
# Simulation
#
# A small simulation as in Matilainen et al (2015)
#
# Set run_simulation <- TRUE to run it. With FALSE you can source() the file
# to load only the functions above.
# =============================================================================

run_simulation <- FALSE

if (run_simulation) {

  set.seed(26051999)   # one seed controls everything (sources, columns, M, FastICA)
  n_observations <- 5000
  dimension <- 2       # pairwise objective function so that 3D becomes feasible, ok for n=5000
  n_simulations <- 500
  n_methods <- 8
  n <- n_observations

  amari_errors_setting_1 <- matrix(0, n_methods, n_simulations)
  amari_errors_setting_2 <- matrix(0, n_methods, n_simulations)
  amari_errors_setting_3 <- matrix(0, n_methods, n_simulations)
  amari_errors_setting_4 <- matrix(0, n_methods, n_simulations)

  # The 8 methods, applied in the same way in every setting. In Python this
  # block is repeated four times; here it is written once as a function.
  # Returns the vector of 8 Amari errors.
  evaluate_methods <- function(sim_S, setting) {
    chosen_cols <- sample(5, size = dimension, replace = FALSE)
    sim_S <- sim_S[, chosen_cols, drop = FALSE]
    sim_M <- mixmat(dimension)
    X_data <- sim_S %*% t(sim_M)
    wh <- my_whitener(X_data, colMeans(X_data), cov(X_data))
    whitener_classic <- wh$whitening_matrix
    X_whitened_classic <- wh$Z
    M_true_classic <- whitener_classic %*% sim_M

    errors <- numeric(n_methods)

    # 1. dCovICA (lag 0 only)
    W_dCovICA <- optimize_joint_dCovICA(X_whitened_classic, lags = 0)$W
    errors[1] <- amari_error(W_dCovICA, M_true_classic, standardize = TRUE)

    # 2. dCovICA with lags 0:4
    W_dCovICA_lagged <- optimize_joint_dCovICA(X_whitened_classic, lags = 0:4)$W
    errors[2] <- amari_error(W_dCovICA_lagged, M_true_classic, standardize = TRUE)

    # 3. FastICA (fun = "exp"). The demixing matrix acting on the original
    #    data is t(K %*% W) (equivalent of sklearn's components_).
    fastica <- fastICA::fastICA(X_data, n.comp = dimension, fun = "exp")
    W_fastICA <- t(fastica$K %*% fastica$W)
    errors[3] <- amari_error(W_fastICA, sim_M, standardize = TRUE)

    # 4. SOBI
    W_SOBI <- coef(JADE::SOBI(X_data, k = 1:12))
    errors[4] <- amari_error(W_SOBI, sim_M, standardize = TRUE)

    # 5. gFOBI
    W_gFOBI <- coef(tsBSS::gFOBI(X_data, k = 0:12))
    errors[5] <- amari_error(W_gFOBI, sim_M, standardize = TRUE)

    # 6. gJADE (may fail: then NA)
    W_gJADE <- tryCatch(
      coef(tsBSS::gJADE(X_data, k = 0:12)),
      error = function(e) {
        warning(sprintf("tsBSS::gJADE threw an error in setting %d. Returning NULL.", setting))
        NULL
      }
    )
    if (is.null(W_gJADE)) {
      errors[6] <- NA
      cat(sprintf("nan in setting %d\n", setting))
    } else {
      errors[6] <- amari_error(W_gJADE, sim_M, standardize = TRUE)
    }

    # 7. dCovICA with lags 0:4 and transformation power 2
    W_dCovICA_laggedtr2 <- optimize_joint_dCovICA(X_whitened_classic, lags = 0:4, transf = 2)$W
    errors[7] <- amari_error(W_dCovICA_laggedtr2, M_true_classic, standardize = TRUE)

    # 8. dCovICA with lags 0:4 and transformation power 4
    W_dCovICA_laggedtr4 <- optimize_joint_dCovICA(X_whitened_classic, lags = 0:4, transf = 4)$W
    errors[8] <- amari_error(W_dCovICA_laggedtr4, M_true_classic, standardize = TRUE)

    errors
  }

  # fGarch::garchSim returns a timeSeries object: as.numeric() turns it into a vector
  garch <- function(spec) as.numeric(fGarch::garchSim(spec, n = n))

  for (i in seq_len(n_simulations)) {
    print(i - 1)  # Python counts from 0

    # ---------- setting 1: ARMA, Gaussian innovations ----------
    s1 <- arima.sim(model = list(ar = c(0.7)), n = n, rand.gen = rnorm)
    s2 <- arima.sim(model = list(ma = c(0.5, -0.2)), n = n, rand.gen = rnorm)
    s3 <- arima.sim(model = list(ar = c(0.4, 0.2, -0.1, 0.1, -0.1), ma = c(0.3, 0.5)),
                    n = n, rand.gen = rnorm)
    s4 <- arima.sim(model = list(ar = c(0.6, 0.1, -0.2), ma = c(0.3, 0.1, -0.1, 0.2, 0.1, 0.3, -0.2)),
                    n = n, rand.gen = rnorm)
    s5 <- arima.sim(model = list(ma = c(-0.41, 0.57, 0.57, 0.03, -0.39, 0.15, -0.02, -0.48, 0.61, 0.64)),
                    n = n, rand.gen = rnorm)
    sim_S <- cbind(s1, s2, s3, s4, s5)
    amari_errors_setting_1[, i] <- evaluate_methods(sim_S, setting = 1)

    # ---------- setting 2: ARMA, t innovations ----------
    s1 <- arima.sim(model = list(ar = c(0.7)), n = n,
                    rand.gen = function(size) rt(size, df = 9))
    s2 <- arima.sim(model = list(ma = c(0.5, -0.2)), n = n, rand.gen = rnorm)
    s3 <- arima.sim(model = list(ar = c(0.4, 0.2, -0.1, 0.1, -0.1), ma = c(0.3, 0.5)), n = n,
                    rand.gen = function(size) rt(size, df = 10))
    s4 <- arima.sim(model = list(ar = c(0.6, 0.1, -0.2), ma = c(0.3, 0.1, -0.1, 0.2, 0.1, 0.3, -0.2)), n = n,
                    rand.gen = function(size) rt(size, df = 9))
    s5 <- arima.sim(model = list(ma = c(-0.41, 0.57, 0.57, 0.03, -0.39, 0.15, -0.02, -0.48, 0.61, 0.64)), n = n,
                    rand.gen = function(size) rt(size, df = 10))
    sim_S <- cbind(s1, s2, s3, s4, s5)
    amari_errors_setting_2[, i] <- evaluate_methods(sim_S, setting = 2)

    # ---------- setting 3: GARCH, Gaussian innovations ----------
    s1 <- garch(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.7)))
    s2 <- garch(fGarch::garchSpec(model = list(alpha = c(0.13, 0.05, 0.04, 0, 0.04, 0.03, 0, 0.03, 0.02, 0.02), beta = 0)))
    s3 <- garch(fGarch::garchSpec(model = list(alpha = c(0.20, 0.07, 0.05, 0.04), beta = 0)))
    s4 <- garch(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.8)))
    s5 <- garch(fGarch::garchSpec(model = list(alpha = c(0.1, 0.05, 0.03), beta = 0.5)))
    sim_S <- cbind(s1, s2, s3, s4, s5)
    amari_errors_setting_3[, i] <- evaluate_methods(sim_S, setting = 3)

    # ---------- setting 4: GARCH, t innovations ----------
    s1 <- garch(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.7, shape = 9), cond.dist = "std"))
    s2 <- garch(fGarch::garchSpec(model = list(alpha = c(0.13, 0.05, 0.04, 0, 0.04, 0.03, 0, 0.03, 0.02, 0.02), beta = 0)))
    s3 <- garch(fGarch::garchSpec(model = list(alpha = c(0.20, 0.07, 0.05, 0.04), beta = 0, shape = 10), cond.dist = "std"))
    s4 <- garch(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.8, shape = 9), cond.dist = "std"))
    s5 <- garch(fGarch::garchSpec(model = list(alpha = c(0.1, 0.05, 0.03), beta = 0.5, shape = 10), cond.dist = "std"))
    sim_S <- cbind(s1, s2, s3, s4, s5)
    amari_errors_setting_4[, i] <- evaluate_methods(sim_S, setting = 4)
  }

  means <- cbind(
    rowMeans(amari_errors_setting_1, na.rm = TRUE),
    rowMeans(amari_errors_setting_2, na.rm = TRUE),
    rowMeans(amari_errors_setting_3, na.rm = TRUE),
    rowMeans(amari_errors_setting_4, na.rm = TRUE)
  )
  df <- data.frame(
    means,
    row.names = c(
      "dCovICA",
      "dCovICA_mlags",
      "fastICA",
      "SOBI",
      "gFOBI",
      "gJADE",
      "dCovICA_mlags_tr2",
      "dCovICA_mlags_tr4"
    )
  )
  colnames(df) <- c("setting_1", "setting_2", "setting_3", "setting_4")
  print(df)

  write.csv(
    df,
    sprintf("oct27_amaripersetting_dimension%d_n%d_nsim%d_8methods.csv",
            dimension, n_observations, n_simulations),
    row.names = TRUE
  )
}
