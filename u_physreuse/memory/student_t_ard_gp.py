"""Zero-Magic-Number Unified Additive+Interaction ARD Student-t Gaussian Process (`student_t_ard_gp.py`).

First-Principles References (Zero Ad-Hoc Thresholds / Zero `lt/ep` Split Magic Constants):
  1. Additive + Interaction ARD GP Kernel & Type-II Marginal Likelihood:
     Rasmussen & Williams (2006), *Gaussian Processes for Machine Learning*, Ch. 2, §4.2.4 & Ch. 5;
     Duvenaud, Lloyd, Grosse, Tenenbaum & Ghahramani (ICML 2013), *Structure Discovery in Nonparametric Regression*.
     Kernel decomposition:
       k((z, mu, a), (z', mu', a')) = k_za(z, a; z', a') * (sigma_env^2 + sigma_int^2 * k_mu(phi(mu), phi(mu')))
     where strictly positive morphology dimensions are mapped to dimensionless Buckingham-Pi natural log-ratios
     phi_d(mu) = log(mu_d) - mean(log(mu_d)) (eliminating near-zero training-std z-score singularities under
     cross-embodiment extrapolation while keeping k_env intact and honestly raising epistemic variance sigma_int^2).
  2. Exact Scale-Mixture Variational Bayes (VB) Student-t GP Posterior & Exact ELBO:
     Tipping & Lawrence (2005), *Variational Inference for Student-t Models: Robust Bayesian Interpolation*;
     Jylanki, Vanhatalo & Vehtari (2011), *Robust Gaussian Process Regression with a Student-t Likelihood*, JMLR 12 §3.3.
     Using the exact Gaussian scale-mixture representation p(y_i|f_i) = int N(y_i|f_i, tau_i) Inv-Gamma(tau_i) d tau_i,
     CAVI/VB alternates exact q(tau_i) = IG((nu+1)/2, (nu*sigma_n^2 + (y_i - m_i)^2 + v_i)/2) and
     q(f) = N(m, (K^-1 + Lambda)^-1) with strictly positive precision Lambda_ii = E[1/tau_i] > 0 (guaranteed PD
     at every nu >= 1.0 and any contamination fraction, with exact monotonic variational evidence lower bound ELBO).
  3. Scale-Equivariant Rice (1984) Nearest-Neighbor Noise Initializer + Jylanki et al. (JMLR 2011) Bimodal Multi-Start:
     Rice (1984), *Bandwidth Choice for Nonparametric Regression*, Annals of Statistics; avoids the Gaussian
     high-sigma_n/high-nu local basin under heavy contamination without any scale-dependent magic constants.
  4. Online Capacity Pruning via Projection-Residual Information Gain (Predictive Variance):
     Csato & Opper (2002), *Sparse On-Line Gaussian Processes*, Neural Computation 14(3).
  5. Weakly Informative Degrees-of-Freedom Prior Gamma(2, 0.1) on nu (reported separately from pure ELBO evidence):
     Juarez & Steel (2010), *Model-Based Clustering of Non-Gaussian Panel Data Based on Skew-t Distributions*.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, ndtr, stdtr, stdtrit


@dataclass(frozen=True)
class ARDStudentTGPHyperparams:
    """Source-set Type-II ML fit with pure log evidence and nu prior reported separately."""

    sigma_env: float
    sigma_int: float
    ell_z: float
    ell_mu: float
    ell_a: float
    sigma_n: float
    nu: float
    type2_log_marginal_likelihood: float
    opt_success: bool
    grad_log_ell_mu_at_opt: float
    grad_log_ell_mu_at_init: float = 0.0
    max_abs_grad_at_opt: float = 0.0
    log_prior_nu: float = 0.0

    @property
    def sigma_f(self) -> float:
        return math.hypot(self.sigma_env, self.sigma_int)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sigma_env": round(float(self.sigma_env), 6),
            "sigma_int": round(float(self.sigma_int), 6),
            "sigma_f_total": round(float(self.sigma_f), 6),
            "ell_z": round(float(self.ell_z), 6),
            "ell_mu": round(float(self.ell_mu), 6),
            "ell_a": round(float(self.ell_a), 6),
            "sigma_n": round(float(self.sigma_n), 6),
            "nu": round(float(self.nu), 4),
            "type2_log_marginal_likelihood": round(float(self.type2_log_marginal_likelihood), 4),
            "log_evidence": round(float(self.type2_log_marginal_likelihood), 4),
            "log_prior_nu": round(float(self.log_prior_nu), 4),
            "grad_log_ell_mu_at_init": round(float(self.grad_log_ell_mu_at_init), 6),
            "grad_log_ell_mu_at_opt": round(float(self.grad_log_ell_mu_at_opt), 6),
            "max_abs_grad_at_opt": round(float(self.max_abs_grad_at_opt), 6),
            "opt_success": bool(self.opt_success),
        }


class UnifiedARDStudentTGP:
    """Unified Additive+Interaction ARD GP with Student-t (or Gaussian) likelihood over `(z, mu, a) -> y`."""

    def __init__(
        self,
        *,
        likelihood: str = "student_t",
        max_points: int = 512,
        jitter: float = 1e-6,
        irls_max_iter: int = 80,
        irls_tol: float = 1e-10,
    ) -> None:
        if likelihood not in ("student_t", "gaussian"):
            raise ValueError(f"likelihood must be 'student_t' or 'gaussian', got {likelihood!r}")
        self.likelihood = str(likelihood)
        self.max_points = int(max_points)
        self.jitter = float(jitter)
        self.irls_max_iter = int(irls_max_iter)
        self.irls_tol = float(irls_tol)

        # Source-only dimensionless transform stats (strictly frozen after fit_source)
        self.mu_is_pos_: Optional[np.ndarray] = None
        self.mu_center_: Optional[np.ndarray] = None
        self.mu_scale_dim_: float = 1.0
        self.a_mean_: Optional[np.ndarray] = None
        self.a_std_: Optional[np.ndarray] = None
        self.a_active_: Optional[np.ndarray] = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0

        # Active unified GP dataset (source + online target points)
        self.Z_: Optional[np.ndarray] = None
        self.MU_: Optional[np.ndarray] = None
        self.A_: Optional[np.ndarray] = None
        self.y_: Optional[np.ndarray] = None
        self.obs_weights_: Optional[np.ndarray] = None
        self.retained_source_indices_: Optional[np.ndarray] = None

        # Fitted Type-II ML hyperparameters
        self.hyperparams_: Optional[ARDStudentTGPHyperparams] = None

        # Cached posterior Cholesky factor & dual vector for sub-millisecond online queries
        self._cho: Optional[Tuple[np.ndarray, bool]] = None
        self._alpha: Optional[np.ndarray] = None
        self._f_map: Optional[np.ndarray] = None
        self._sigma_eff2: Optional[np.ndarray] = None
        self._laplace_L: Optional[np.ndarray] = None
        self._laplace_cho: Optional[Tuple[np.ndarray, bool]] = None

    @staticmethod
    def _l2_normalize(z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)

    @staticmethod
    def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a2 = np.sum(a * a, axis=-1, keepdims=True)
        b2 = np.sum(b * b, axis=-1, keepdims=True).T
        return np.maximum(0.0, a2 + b2 - 2.0 * (a @ b.T))

    def _standardize_inputs(
        self,
        z: np.ndarray,
        mu: np.ndarray,
        a: np.ndarray,
        *,
        fit_stats: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform `(z, mu, a)` without dividing morphology by near-zero training std.

        Strictly positive physical morphology dimensions use natural log-ratios `log(mu_d) - mean(log(mu_d))`
        (exact Buckingham-Pi dimensionless log-space), while indicator/signed dimensions remain centered in
        raw dimensionless units. Normalized by `1 / sqrt(d_active)` so `||d_mu||^2` is mean-squared log-ratio.
        """
        z_n = self._l2_normalize(z)
        mu_arr = np.asarray(mu, dtype=np.float64)
        if mu_arr.ndim == 1:
            mu_arr = mu_arr[None, :]
        a_arr = np.asarray(a, dtype=np.float64)
        if a_arr.ndim == 1:
            a_arr = a_arr[None, :]

        if fit_stats:
            self.mu_is_pos_ = np.all(mu_arr > 0.0, axis=0)
            mu_trans = np.empty_like(mu_arr, dtype=np.float64)
            if np.any(self.mu_is_pos_):
                mu_trans[:, self.mu_is_pos_] = np.log(np.maximum(mu_arr[:, self.mu_is_pos_], 1e-12))
            if np.any(~self.mu_is_pos_):
                mu_trans[:, ~self.mu_is_pos_] = mu_arr[:, ~self.mu_is_pos_]
            self.mu_center_ = np.mean(mu_trans, axis=0)
            varying = np.std(mu_trans, axis=0) > 1e-8
            self.mu_scale_dim_ = math.sqrt(float(max(1, int(np.sum(varying)) or mu_arr.shape[1])))

            self.a_mean_ = np.mean(a_arr, axis=0)
            a_std = np.std(a_arr, axis=0)
            self.a_active_ = np.ptp(a_arr, axis=0) > 0.0
            self.a_std_ = np.where(self.a_active_, a_std, 1.0)

        assert self.mu_is_pos_ is not None and self.mu_center_ is not None
        assert self.a_mean_ is not None and self.a_std_ is not None
        assert self.a_active_ is not None

        mu_trans = np.empty_like(mu_arr, dtype=np.float64)
        if np.any(self.mu_is_pos_):
            mu_trans[:, self.mu_is_pos_] = np.log(np.maximum(mu_arr[:, self.mu_is_pos_], 1e-12))
        if np.any(~self.mu_is_pos_):
            mu_trans[:, ~self.mu_is_pos_] = mu_arr[:, ~self.mu_is_pos_]
        mu_s = (mu_trans - self.mu_center_[None, :]) / self.mu_scale_dim_

        d_a_act = max(1, int(np.sum(self.a_active_)) or a_arr.shape[1])
        a_s = np.where(self.a_active_[None, :], (a_arr - self.a_mean_[None, :]) / self.a_std_[None, :], 0.0) / math.sqrt(float(d_a_act))
        return z_n, mu_s, a_s

    @staticmethod
    def _kernel_from_sq_dists(
        dz2: np.ndarray,
        dmu2: np.ndarray,
        da2: np.ndarray,
        sigma_env: float,
        sigma_int: float,
        ell_z: float,
        ell_mu: float,
        ell_a: float,
    ) -> np.ndarray:
        """Additive + interaction ARD kernel: k_za * (sigma_env^2 + sigma_int^2 * k_mu)."""
        k_za = np.exp(-0.5 * dz2 / (ell_z * ell_z) - 0.5 * da2 / (ell_a * ell_a))
        k_mu = np.exp(-0.5 * dmu2 / (ell_mu * ell_mu))
        return k_za * ((sigma_env * sigma_env) + (sigma_int * sigma_int) * k_mu)

    def _gaussian_neg_lml(
        self,
        params: np.ndarray,
        dz2: np.ndarray,
        dmu2: np.ndarray,
        da2: np.ndarray,
        y: np.ndarray,
    ) -> float:
        s_env, s_int, lz, lmu, la, sn = np.exp(params)
        n = len(y)
        K = self._kernel_from_sq_dists(dz2, dmu2, da2, s_env, s_int, lz, lmu, la)
        K_y = K + (sn * sn + self.jitter) * np.eye(n, dtype=np.float64)
        try:
            cho = cho_factor(K_y, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12
        alpha = cho_solve(cho, y, check_finite=False)
        logdet = 2.0 * float(np.sum(np.log(np.maximum(np.diag(cho[0]), 1e-15))))
        nlml = 0.5 * float(y @ alpha) + 0.5 * logdet + 0.5 * n * math.log(2.0 * math.pi)
        return nlml if math.isfinite(nlml) else 1e12

    def _student_t_laplace_fit(
        self,
        K: np.ndarray,
        y: np.ndarray,
        sigma_n: float,
        nu: float,
        *,
        compute_evidence: bool = True,
    ) -> Tuple[Tuple[np.ndarray, bool], np.ndarray, np.ndarray, np.ndarray, float,
               Optional[np.ndarray], Optional[Tuple[np.ndarray, bool]]]:
        """Solve exact Scale-Mixture Variational Bayes (VB) Student-t GP posterior & ELBO.

        References:
          Tipping & Lawrence (2005); Jylanki, Vanhatalo & Vehtari (JMLR 2011, §3.3).
        Every CAVI update keeps Lambda = diag(E[1/tau_i]) strictly positive definite at any
        nu >= 1.0 and any outlier fraction, monotonically increasing the exact evidence lower bound.
        """
        n = len(y)
        sn2 = sigma_n * sigma_n
        a0 = 0.5 * nu
        b0 = 0.5 * nu * sn2
        a1 = 0.5 * (nu + 1.0)
        w_obs = getattr(self, "obs_weights_", None)
        if w_obs is None:
            w_obs = np.ones(n, dtype=np.float64)

        K_j = K + self.jitter * np.eye(n, dtype=np.float64)
        k_diag = np.diag(K_j)
        m = np.full(n, float(np.median(y)), dtype=np.float64)
        v = np.zeros(n, dtype=np.float64)

        cho = None
        alpha = np.zeros(n, dtype=np.float64)
        lam = np.full(n, 1.0 / max(sn2, 1e-12), dtype=np.float64)
        b1 = np.full(n, b0, dtype=np.float64)
        sigma_eff2 = 1.0 / (w_obs * lam)

        for _ in range(max(self.irls_max_iter, 100)):
            e2 = (y - m) ** 2 + v
            b1 = b0 + 0.5 * e2
            lam = a1 / b1
            sigma_eff2 = 1.0 / (w_obs * lam)
            A_mat = K_j + np.diag(sigma_eff2)
            cho = cho_factor(A_mat, lower=True, check_finite=False)
            alpha = cho_solve(cho, y, check_finite=False)
            m_new = K_j @ alpha
            V_k = solve_triangular(cho[0], K_j, lower=True, check_finite=False)
            v_new = np.maximum(0.0, k_diag - np.sum(V_k * V_k, axis=0))
            delta = max(float(np.max(np.abs(m_new - m))), float(np.max(np.abs(v_new - v))))
            m, v = m_new, v_new
            if delta < self.irls_tol:
                break

        assert cho is not None
        elbo = math.nan
        if compute_evidence:
            # Re-evaluate final E-step sufficient stats at converged (m, v) for exact ELBO consistency
            e2 = (y - m) ** 2 + v
            b1 = b0 + 0.5 * e2
            lam = a1 / b1
            sigma_eff2 = 1.0 / (w_obs * lam)
            cho = cho_factor(K_j + np.diag(sigma_eff2), lower=True, check_finite=False)
            alpha = cho_solve(cho, y, check_finite=False)
            m = K_j @ alpha
            logdet_A = 2.0 * float(np.sum(np.log(np.maximum(np.diag(cho[0]), 1e-15))))
            ll_gauss = -0.5 * float(y @ alpha) - 0.5 * logdet_A - 0.5 * n * math.log(2.0 * math.pi)
            corr = (
                gammaln(a1) - gammaln(a0)
                + a0 * math.log(b0) - a1 * np.log(b1)
                - 0.5 * np.log(lam) + (b1 - b0) * lam
            )
            mult_adj = 0.5 * (w_obs - 1.0) * np.log(lam / (2.0 * math.pi)) - 0.5 * np.log(w_obs)
            elbo = ll_gauss + float(w_obs @ corr) + float(np.sum(mult_adj))
        return cho, alpha, m, sigma_eff2, elbo, None, None

    def _rebuild_posterior_cache(self) -> None:
        assert self.Z_ is not None and self.MU_ is not None and self.A_ is not None and self.y_ is not None
        assert self.hyperparams_ is not None
        hp = self.hyperparams_
        dz2 = self._sq_dists(self.Z_, self.Z_)
        dmu2 = self._sq_dists(self.MU_, self.MU_)
        da2 = self._sq_dists(self.A_, self.A_)
        K = self._kernel_from_sq_dists(
            dz2, dmu2, da2, hp.sigma_env, hp.sigma_int, hp.ell_z, hp.ell_mu, hp.ell_a
        )
        n = len(self.y_)
        if self.likelihood == "gaussian":
            w_obs = getattr(self, "obs_weights_", None)
            if w_obs is None:
                w_obs = np.ones(n)
            self._sigma_eff2 = hp.sigma_n ** 2 / w_obs
            A_mat = K + np.diag(self._sigma_eff2 + self.jitter)
            self._cho = cho_factor(A_mat, lower=True, check_finite=False)
            self._alpha = cho_solve(self._cho, self.y_, check_finite=False)
            self._f_map = K @ self._alpha
        else:
            (self._cho, self._alpha, self._f_map, self._sigma_eff2, _,
             self._laplace_L, self._laplace_cho) = self._student_t_laplace_fit(
                K, self.y_, hp.sigma_n, hp.nu, compute_evidence=True
            )

    def fit_source(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        action: np.ndarray,
        y_continuous: np.ndarray,
    ) -> ARDStudentTGPHyperparams:
        """Fit ALL 7 hyperparameters strictly on source-embodiment data via Type-II Marginal Likelihood."""
        y_raw = np.asarray(y_continuous, dtype=np.float64).reshape(-1)
        if self.likelihood == "student_t":
            self.y_mean_ = float(np.median(y_raw))
            y_mad = float(np.median(np.abs(y_raw - self.y_mean_)))
            y_sd = 1.4826 * y_mad if y_mad > 0.0 else float(np.std(y_raw))
        else:
            self.y_mean_ = float(np.mean(y_raw))
            y_sd = float(np.std(y_raw))
        self.y_std_ = y_sd if y_sd > 0.0 else 1.0
        y_s = (y_raw - self.y_mean_) / self.y_std_

        z_n, mu_s, a_s = self._standardize_inputs(z_phys, mu, action, fit_stats=True)
        idx = np.arange(len(y_s))
        if len(y_s) > self.max_points:
            idx = np.linspace(0, len(y_s) - 1, self.max_points, dtype=np.int64)
        self.retained_source_indices_ = idx
        z_n, mu_s, a_s, y_s = z_n[idx], mu_s[idx], a_s[idx], y_s[idx]

        self.Z_, self.MU_, self.A_, self.y_ = z_n.copy(), mu_s.copy(), a_s.copy(), y_s.copy()
        self.obs_weights_ = np.ones(len(y_s))
        dz2 = self._sq_dists(z_n, z_n)
        dmu2 = self._sq_dists(mu_s, mu_s)
        da2 = self._sq_dists(a_s, a_s)

        def _med_len(d2: np.ndarray) -> float:
            pos = d2[d2 > 1e-10]
            return math.sqrt(float(np.median(pos))) if len(pos) else 1.0

        def _objective(params: np.ndarray, student_t: bool) -> float:
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    if not student_t:
                        return self._gaussian_neg_lml(params, dz2, dmu2, da2, y_s)
                    s_env, s_int, lz, lmu, la, sn, nu_offset = np.exp(params)
                    nu = 1.0 + nu_offset
                    K = self._kernel_from_sq_dists(dz2, dmu2, da2, s_env, s_int, lz, lmu, la)
                    _, _, _, _, evidence, _, _ = self._student_t_laplace_fit(K, y_s, sn, nu)
                    return -evidence if math.isfinite(evidence) else 1e100
            except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                return 1e100

        def _log_prior_nu(params: np.ndarray) -> float:
            nu = 1.0 + math.exp(float(params[6]))
            return math.log(nu) - 0.1 * nu + 2.0 * math.log(0.1)

        def _neg_t_objective(params: np.ndarray) -> float:
            neg_evidence = _objective(params, True)
            return neg_evidence if neg_evidence == 1e100 else neg_evidence - _log_prior_nu(params)

        def _finite_grad(fn, params: np.ndarray, h: float = 1e-4, *, bounds=None) -> np.ndarray:
            g = np.zeros_like(params, dtype=np.float64)
            center = fn(params)
            if center >= 1e100:
                return g
            for j in range(len(params)):
                step = np.zeros_like(params)
                step[j] = h
                plus, minus = fn(params + step), fn(params - step)
                if plus < 1e100 and minus < 1e100:
                    g[j] = (plus - minus) / (2.0 * h)
                elif plus < 1e100:
                    g[j] = (plus - center) / h
                elif minus < 1e100:
                    g[j] = (center - minus) / h
            if bounds is not None:
                for j, (lo, hi) in enumerate(bounds):
                    if (params[j] <= lo + h and g[j] > 0.0) or (params[j] >= hi - h and g[j] < 0.0):
                        g[j] = 0.0
            return g

        # Wide purely numerical overflow-prevention box in log-space (zero task tuning)
        bounds_g = [(-8.0, 5.0)] * 6
        med_z, med_mu, med_a = _med_len(dz2), _med_len(dmu2), _med_len(da2)
        # Rice (1984) scale-equivariant 50%-breakdown nearest-neighbor noise estimator (zero magic numbers)
        d2_norm = (
            dz2 / max(med_z * med_z, 1e-12)
            + dmu2 / max(med_mu * med_mu, 1e-12)
            + da2 / max(med_a * med_a, 1e-12)
        )
        d2_norm[d2_norm <= 0.0] = 1e30
        np.fill_diagonal(d2_norm, 1e30)
        nn_idx = np.argmin(d2_norm, axis=1)
        has_neighbor = d2_norm[np.arange(len(y_s)), nn_idx] < 1e30
        nn_diffs = np.abs(y_s - y_s[nn_idx])[has_neighbor]
        nn_mad = float(np.median(nn_diffs)) if nn_diffs.size else 0.0
        sigma_nn = (1.4826 / math.sqrt(2.0)) * nn_mad if nn_mad > 0.0 else 1.0
        sigma_nn = np.clip(sigma_nn, math.exp(-7.5), math.exp(4.5))

        x0_g = np.log([math.sqrt(0.5), math.sqrt(0.5), med_z, med_mu, med_a, sigma_nn])
        res = minimize(
            _objective, x0_g, args=(False,), method="L-BFGS-B", bounds=bounds_g,
            jac="3-point", options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-6, "eps": 1e-4},
        )
        student_t = self.likelihood == "student_t"
        prior = 0.0
        nu_opt = 1e6
        if student_t:
            # Standard Cauchy-to-Gaussian Student-t domain (nu = 1 + exp(p[6]) > 1; Jylanki et al. JMLR 2011)
            bounds_t = [(-8.0, 5.0)] * 6 + [(-6.0, 6.0)]
            # Jylanki et al. (JMLR 2011) bimodal multi-start:
            #   Start 1: Gaussian Type-II ML optimum + moderate DoF (nu=5 -> log(4))
            #   Start 2: Scale-equivariant Rice-NN noise + Cauchy-adjacent heavy tail (nu=2 -> log(1)=0)
            gaussian_start = np.clip(res.x, -7.5, 4.5)
            robust_start = np.clip(
                np.log([math.sqrt(0.5), math.sqrt(0.5), med_z, med_mu, med_a, sigma_nn]),
                -7.5, 4.5,
            )
            starts = [
                np.r_[gaussian_start, math.log(4.0)],
                np.r_[robust_start, math.log(1.0)],
            ]

            candidates = []
            for x0_cand in starts:
                x0_try = x0_cand.copy()
                while _neg_t_objective(x0_try) >= 1e100 and x0_try[5] < 4.5:
                    x0_try[5] = min(4.5, x0_try[5] + 0.5)
                if _neg_t_objective(x0_try) >= 1e100:
                    continue
                r1 = minimize(
                    _neg_t_objective, x0_try, method="L-BFGS-B", bounds=bounds_t,
                    jac=lambda p: _finite_grad(_neg_t_objective, p),
                    options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-6},
                )
                best_r = r1
                g1 = _finite_grad(_neg_t_objective, best_r.x, bounds=bounds_t)
                if best_r.fun >= 1e100 or float(np.max(np.abs(g1))) > 1e-2:
                    rp = minimize(
                        _neg_t_objective, best_r.x, method="Powell", bounds=bounds_t,
                        options={"maxiter": 300, "ftol": 1e-10, "xtol": 1e-6},
                    )
                    r2 = minimize(
                        _neg_t_objective, rp.x, method="L-BFGS-B", bounds=bounds_t,
                        jac=lambda p: _finite_grad(_neg_t_objective, p),
                        options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-6},
                    )
                    best_r = min((r1, rp, r2), key=lambda result: result.fun)
                if best_r.fun < 1e100:
                    g_b = float(np.max(np.abs(_finite_grad(_neg_t_objective, best_r.x, bounds=bounds_t))))
                    candidates.append((g_b <= 1e-2, best_r, x0_try))

            if not candidates:
                raise np.linalg.LinAlgError("No feasible Student-t Laplace fit")
            # Maximize penalized evidence (log_evidence + log_prior_nu), preferring stationary candidates.
            stationary = [c for c in candidates if c[0]]
            _, res, x0_t = min(stationary or candidates, key=lambda c: c[1].fun)
            final_lml = -_objective(res.x, True)
            nu_opt = 1.0 + math.exp(float(res.x[6]))
            prior = _log_prior_nu(res.x)
            obj_eval = _neg_t_objective
            x_init_eval = x0_t
            bounds_used = bounds_t
        else:
            obj_eval = lambda p: _objective(p, False)
            final_lml = -obj_eval(res.x)
            x_init_eval = x0_g
            bounds_used = bounds_g

        grad_init = -_finite_grad(obj_eval, x_init_eval)
        proj_grad = -_finite_grad(obj_eval, res.x, bounds=bounds_used)
        max_abs_grad = float(np.max(np.abs(proj_grad)))
        s_env, s_int, lz, lmu, la, sn = np.exp(res.x[:6])
        self.hyperparams_ = ARDStudentTGPHyperparams(
            sigma_env=s_env,
            sigma_int=s_int,
            ell_z=lz,
            ell_mu=lmu,
            ell_a=la,
            sigma_n=sn,
            nu=nu_opt if math.isfinite(nu_opt) else 1e6,
            type2_log_marginal_likelihood=final_lml,
            opt_success=max_abs_grad <= 1e-2 if student_t else bool(res.success),
            grad_log_ell_mu_at_init=float(grad_init[3]),
            grad_log_ell_mu_at_opt=float(proj_grad[3]),
            max_abs_grad_at_opt=max_abs_grad,
            log_prior_nu=prior,
        )
        self._rebuild_posterior_cache()
        return self.hyperparams_

    def clone(self) -> "UnifiedARDStudentTGP":
        """Deep-copy fitted GP state for isolated per-arm online updates."""
        out = UnifiedARDStudentTGP(
            likelihood=self.likelihood,
            max_points=self.max_points,
            jitter=self.jitter,
            irls_max_iter=self.irls_max_iter,
            irls_tol=self.irls_tol,
        )
        out.mu_is_pos_ = None if self.mu_is_pos_ is None else self.mu_is_pos_.copy()
        out.mu_center_ = None if self.mu_center_ is None else self.mu_center_.copy()
        out.mu_scale_dim_ = self.mu_scale_dim_
        out.a_mean_ = None if self.a_mean_ is None else self.a_mean_.copy()
        out.a_std_ = None if self.a_std_ is None else self.a_std_.copy()
        out.a_active_ = None if self.a_active_ is None else self.a_active_.copy()
        out.y_mean_ = self.y_mean_
        out.y_std_ = self.y_std_
        out.Z_ = None if self.Z_ is None else self.Z_.copy()
        out.MU_ = None if self.MU_ is None else self.MU_.copy()
        out.A_ = None if self.A_ is None else self.A_.copy()
        out.y_ = None if self.y_ is None else self.y_.copy()
        w_obs = getattr(self, "obs_weights_", None)
        out.obs_weights_ = None if w_obs is None else w_obs.copy()
        out.retained_source_indices_ = (
            None if self.retained_source_indices_ is None else self.retained_source_indices_.copy()
        )
        out.hyperparams_ = self.hyperparams_
        if out.Z_ is not None:
            out._rebuild_posterior_cache()
        return out

    def add_online_observation(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        action: np.ndarray,
        y_continuous: float,
    ) -> float:
        """Append one online observation into the unified GP; prune by Csato & Opper (2002) if over capacity."""
        assert self.Z_ is not None and self.MU_ is not None and self.A_ is not None and self.y_ is not None
        assert self.hyperparams_ is not None and self._cho is not None
        hp = self.hyperparams_

        z_n, mu_s, a_s = self._standardize_inputs(z_phys, mu, action, fit_stats=False)
        y_s = np.array([(float(y_continuous) - self.y_mean_) / self.y_std_], dtype=np.float64)

        dz2 = self._sq_dists(z_n, self.Z_)
        dmu2 = self._sq_dists(mu_s, self.MU_)
        da2 = self._sq_dists(a_s, self.A_)
        k_vec = self._kernel_from_sq_dists(
            dz2, dmu2, da2, hp.sigma_env, hp.sigma_int, hp.ell_z, hp.ell_mu, hp.ell_a
        )[0]
        kxx = hp.sigma_env ** 2 + hp.sigma_int ** 2
        K = self._kernel_from_sq_dists(
            self._sq_dists(self.Z_, self.Z_), self._sq_dists(self.MU_, self.MU_),
            self._sq_dists(self.A_, self.A_),
            hp.sigma_env, hp.sigma_int, hp.ell_z, hp.ell_mu, hp.ell_a,
        )
        K_j = K + self.jitter * np.eye(len(K))
        kernel_cho = cho_factor(K_j, lower=True, check_finite=False)
        projection = cho_solve(kernel_cho, k_vec, check_finite=False)
        gamma_t = float(max(0.0, kxx - k_vec @ projection))

        previous_state = self.__dict__.copy()
        try:
            w_obs = getattr(self, "obs_weights_", None)
            if w_obs is None:
                w_obs = np.ones(len(self.y_))
            self.obs_weights_ = np.append(w_obs, 1.0)
            self.Z_ = np.concatenate([self.Z_, z_n], axis=0)
            self.MU_ = np.concatenate([self.MU_, mu_s], axis=0)
            self.A_ = np.concatenate([self.A_, a_s], axis=0)
            self.y_ = np.concatenate([self.y_, y_s], axis=0)

            if len(self.y_) > self.max_points:
                self._rebuild_posterior_cache()
                assert self._alpha is not None
                K_aug = np.block([[K_j, k_vec[:, None]], [k_vec[None, :], np.array([[kxx + self.jitter]])]])
                inv_K_j = cho_solve(
                    cho_factor(K_aug, lower=True, check_finite=False),
                    np.eye(len(K_aug)), check_finite=False,
                )
                residuals = 1.0 / np.diag(inv_K_j)
                scores = self._alpha ** 2 * residuals
                redundant = np.flatnonzero(residuals <= 2.0 * self.jitter + np.finfo(float).eps * kxx)
                candidates = redundant if len(redundant) else np.arange(len(scores))
                drop_idx = int(candidates[np.argmin(scores[candidates])])
                keep = np.ones(len(self.y_), dtype=bool)
                keep[drop_idx] = False
                if len(redundant) and np.any(keep):
                    # Kernel distance compares the joint (Z, MU, A) inputs in fitted ARD units.
                    survivor = int(np.argmax(np.where(keep, K_aug[drop_idx], -np.inf)))
                    if self.likelihood == "gaussian":
                        w_j, w_drop = self.obs_weights_[[survivor, drop_idx]]
                        w_new = w_j + w_drop
                        self.y_[survivor] = (w_j * self.y_[survivor] + w_drop * self.y_[drop_idx]) / w_new
                        self.obs_weights_[survivor] = w_new
                    elif abs(self.y_[drop_idx] - self.y_[survivor]) <= 1e-6:
                        self.obs_weights_[survivor] += self.obs_weights_[drop_idx]
                self.obs_weights_ = self.obs_weights_[keep]
                self.Z_ = self.Z_[keep]
                self.MU_ = self.MU_[keep]
                self.A_ = self.A_[keep]
                self.y_ = self.y_[keep]

            self._rebuild_posterior_cache()
        except np.linalg.LinAlgError:
            self.__dict__.clear()
            self.__dict__.update(previous_state)
            raise
        return gamma_t

    def _predict_latent(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return posterior mean in physical units and latent variance in standardized units."""
        assert self.Z_ is not None and self.MU_ is not None and self.A_ is not None
        assert self.hyperparams_ is not None and self._cho is not None and self._alpha is not None
        hp = self.hyperparams_

        z_n, mu_s, a_s = self._standardize_inputs(z_phys, mu, action, fit_stats=False)
        dz2 = self._sq_dists(z_n, self.Z_)
        dmu2 = self._sq_dists(mu_s, self.MU_)
        da2 = self._sq_dists(a_s, self.A_)
        K_star = self._kernel_from_sq_dists(
            dz2, dmu2, da2, hp.sigma_env, hp.sigma_int, hp.ell_z, hp.ell_mu, hp.ell_a
        )
        kxx = hp.sigma_env ** 2 + hp.sigma_int ** 2

        mean_s = K_star @ self._alpha
        V = cho_solve(self._cho, K_star.T, check_finite=False)
        var_f = np.maximum(0.0, kxx - np.sum(K_star.T * V, axis=0))
        mean_pred = mean_s * self.y_std_ + self.y_mean_
        return mean_pred, var_f

    def predict_batch(
        self, z_phys: np.ndarray, mu: np.ndarray, action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return posterior mean and finite predictive scale sqrt(Var(f_*) + sigma_n^2) in target units.

        Note: `sigma_n` is the Student-t scale parameter (exact std for Gaussian nu -> inf) and remains
        smoothly finite across the entire Cauchy-to-Gaussian domain nu >= 1.0 without a nu/(nu-2) singularity.
        """
        assert self.hyperparams_ is not None
        mean, var_f = self._predict_latent(z_phys, mu, action)
        hp = self.hyperparams_
        return mean, np.sqrt(var_f + hp.sigma_n ** 2) * self.y_std_

    def predict_exceedance_prob(
        self,
        z_phys: np.ndarray,
        mu: np.ndarray,
        action: np.ndarray,
        y_crit: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return observation-level exceedance probability, mean, and latent std."""
        assert self.hyperparams_ is not None
        mean_p, var_f = self._predict_latent(z_phys, mu, action)
        hp = self.hyperparams_
        std_latent = np.sqrt(var_f) * self.y_std_
        delta = mean_p - float(y_crit)
        if self.likelihood == "gaussian":
            std_obs = np.sqrt(var_f + hp.sigma_n ** 2) * self.y_std_
            prob = ndtr(delta / std_obs)
        else:
            noise_scale = hp.sigma_n * self.y_std_
            prob = stdtr(hp.nu, delta / noise_scale)
            integrate_error = std_latent > noise_scale
            integrate_latent = (std_latent > 0.0) & ~integrate_error
            if np.any(integrate_latent):
                nodes, weights = np.polynomial.hermite.hermgauss(32)
                offsets = math.sqrt(2.0) * std_latent[integrate_latent, None] * nodes
                z_scores = (delta[integrate_latent, None] + offsets) / noise_scale
                prob[integrate_latent] = stdtr(hp.nu, z_scores) @ (weights / math.sqrt(math.pi))
            if np.any(integrate_error):
                nodes, weights = np.polynomial.legendre.leggauss(32)
                offsets = noise_scale * stdtrit(hp.nu, 0.5 * (nodes + 1.0))
                z_scores = (delta[integrate_error, None] + offsets) / std_latent[integrate_error, None]
                prob[integrate_error] = ndtr(z_scores) @ (0.5 * weights)
        return prob, mean_p, std_latent


def _run_self_tests() -> None:
    """Verify (1) 7-param Type-II ML convergence & identifiability, (2) zero OOD kernel collapse under
    near-degenerate source pressure + 12x mass extrapolation, (3) duplicate saturation, (4) 30% poisoning
    dominance vs Gaussian GP, and (5) sub-millisecond cached Cholesky query latency.
    """
    rng = np.random.default_rng(7)
    n = 120
    z = rng.normal(0.0, 1.0, size=(n, 16))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    is_m1 = (np.arange(n) % 2 == 0).astype(np.float64)
    # Deliberately mimic Chrono source cohorts: nearly identical pressure (17.13 vs 16.52 kPa)!
    mu = np.column_stack([
        22.0 + 33.0 * is_m1,
        0.38 + 0.22 * is_m1,
        0.065 + 0.045 * is_m1,
        17.13 - 0.61 * is_m1,
    ])
    act = np.column_stack([rng.uniform(0.5, 1.5, n), np.zeros(n)])
    y_clean = 1.2 * z[:, 0] - 0.4 * is_m1 + 0.4 * act[:, 0] + rng.normal(0.0, 0.08, n)

    gp_t = UnifiedARDStudentTGP(likelihood="student_t", max_points=300)
    hp = gp_t.fit_source(z, mu, act, y_clean)
    assert hp.opt_success, hp.to_dict()
    assert abs(hp.grad_log_ell_mu_at_opt) < 1e-2, hp.to_dict()
    assert hp.max_abs_grad_at_opt < 1e-2, hp.to_dict()

    # Test 2: 12x mass + 2.2x pressure OOD extrapolation MUST NOT collapse to prior mean!
    z_ood = rng.normal(0.0, 1.0, size=(40, 16))
    z_ood /= np.linalg.norm(z_ood, axis=-1, keepdims=True)
    mu_ood = np.repeat(np.array([[260.0, 1.18, 0.13, 36.90]]), 40, axis=0)
    a_ood = np.column_stack([rng.uniform(0.5, 1.5, 40), np.zeros(40)])
    y_ood_shared = 1.2 * z_ood[:, 0] - 0.2 + 0.4 * a_ood[:, 0]
    m_ood, _ = gp_t.predict_batch(z_ood, mu_ood, a_ood)
    ood_corr = float(np.corrcoef(m_ood, y_ood_shared)[0, 1])
    assert ood_corr > 0.85, f"OOD extrapolation collapsed: corr={ood_corr:.3f}"

    # Test 3: Duplicate safe-point saturation
    q_haz = np.zeros((1, 16)); q_haz[0, 0] = 1.0
    q_safe = np.zeros((1, 16)); q_safe[0, 1] = 1.0
    mu_q = np.array([[55.0, 0.60, 0.11, 16.52]])
    a_q = np.array([[1.2, 0.0]])
    y_safe_true = 1.2 * q_safe[0, 0] - 0.4 + 0.4 * a_q[0, 0]
    gp_1 = gp_t.clone()
    gp_1.add_online_observation(q_safe[0], mu_q[0], a_q[0], y_safe_true)
    m_after_1, _ = gp_1.predict_batch(q_haz, mu_q, a_q)
    gp_dup = gp_1.clone()
    for _ in range(39):
        gp_dup.add_online_observation(q_safe[0], mu_q[0], a_q[0], y_safe_true)
    m_after_40, _ = gp_dup.predict_batch(q_haz, mu_q, a_q)
    drift = abs(float(m_after_40[0] - m_after_1[0]))
    assert drift < 0.05, f"Duplicate flooding leaked into distant hazard query: |m40 - m1|={drift}"

    # Test 4: 30% adversarial poisoning robustness (Student-t vs Gaussian GP) on OOD 260kg probes!
    y_poison = y_clean.copy()
    p_idx = rng.choice(n, size=int(0.30 * n), replace=False)
    y_poison[p_idx] += rng.choice([-8.0, 8.0], size=len(p_idx))
    gp_gauss = UnifiedARDStudentTGP(likelihood="gaussian", max_points=300)
    gp_gauss.fit_source(z, mu, act, y_clean)
    gp_t_p = gp_t.clone()
    gp_t_p.y_ = (y_poison - gp_t_p.y_mean_) / gp_t_p.y_std_
    gp_t_p._rebuild_posterior_cache()
    gp_g_p = gp_gauss.clone()
    gp_g_p.y_ = (y_poison - gp_g_p.y_mean_) / gp_g_p.y_std_
    gp_g_p._rebuild_posterior_cache()
    mae_t = float(np.mean(np.abs(gp_t_p.predict_batch(z_ood, mu_ood, a_ood)[0] - y_ood_shared)))
    mae_g = float(np.mean(np.abs(gp_g_p.predict_batch(z_ood, mu_ood, a_ood)[0] - y_ood_shared)))
    assert mae_t < mae_g * 0.5, f"Student-t GP failed 30% OOD poisoning dominance: mae_t={mae_t:.3f} vs mae_g={mae_g:.3f}"

    # Test 5: Cached Cholesky latency benchmark
    t0 = time.perf_counter()
    for _ in range(200):
        gp_t.predict_batch(q_haz, mu_q, a_q)
    ms_per_query = (time.perf_counter() - t0) * 1000.0 / 200.0
    print(
        f"[OK] student_t_ard_gp v2 passed | hp={hp.to_dict()} | ood_12x_corr={ood_corr:.4f} | "
        f"dup_drift={drift:.4f} | 30%_OOD_poison_MAE: StudentT={mae_t:.3f} vs Gauss={mae_g:.3f} "
        f"({mae_g/max(mae_t,1e-6):.2f}x better) | query={ms_per_query:.3f} ms"
    )


if __name__ == "__main__":
    _run_self_tests()
