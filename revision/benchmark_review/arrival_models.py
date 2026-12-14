"""Release-time forecasts for recorded timestamp batches."""

import numpy as np
from scipy import special
from scipy.optimize import minimize
from scipy.signal import lfilter


def fit_release_clock(edges, raw_times, batch_times):
    """Fixed half-decades on the native grid, with half a batch per band."""
    anchors = (1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000)
    positions = [int(np.argmin(np.abs(edges - t))) for t in anchors]
    cuts = edges[[0, *positions, len(edges)-1]]
    widths = np.diff(cuts)
    if (widths <= 0).any():
        raise ValueError("Release clock breaks must be strictly increasing.")
    batches = np.histogram(np.concatenate(batch_times), cuts)[0]
    executions = np.histogram(np.concatenate(raw_times), cuts)[0]
    rates = (batches + 0.5) / (len(batch_times) * widths)
    # Estimate the execution count of a batch in each band with the same training data.
    marks = (executions + 0.5) / (batches + 0.5)
    return cuts, rates, marks


def band_index(times, cuts):
    return np.minimum(np.searchsorted(cuts, times, side="right")-1, len(cuts)-2)


def normalize(mass):
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("Predictive bin masses must be positive and finite.")
    return mass / mass.sum()


def hawkes_objective(params, gaps, resets, band, remaining, exposure):
    """Negative log likelihood and gradient of a simple exponential Hawkes process."""
    rates = np.exp(params[:-2])
    alpha, beta = params[-2], np.exp(params[-1])
    decay = np.exp(-beta*gaps)
    decay[resets] = 0
    history = np.empty(len(gaps))
    derivative = np.empty(len(gaps))
    level = slope = 0.0
    for i, (factor, gap) in enumerate(zip(decay, gaps, strict=True)):
        level = factor*(1 + level)
        slope = factor*slope - gap*level
        history[i], derivative[i] = level, slope

    intensity = rates[band] + alpha*beta*history
    cdf = -np.expm1(-beta*remaining)
    value = exposure @ rates + alpha*cdf.sum() - np.log(intensity).sum()
    reciprocal = 1/intensity
    gradient = np.r_[
        rates * (exposure - np.bincount(band, weights=reciprocal, minlength=len(rates))),
        cdf.sum() - beta*(history @ reciprocal),
        alpha*beta*(remaining @ np.exp(-beta*remaining)
                    - (history + beta*derivative) @ reciprocal),
    ]
    return value, gradient


def fit_hawkes(batch_times, cuts, rates):
    times = np.concatenate(batch_times)
    starts = np.cumsum([0] + [len(t) for t in batch_times[:-1]])
    gaps = np.diff(times, prepend=times[0])
    gaps[starts] = 0
    if np.any(np.delete(gaps, starts) <= 0):
        raise ValueError("Hawkes likelihood requires strictly ordered batch times.")
    args = (gaps, starts, band_index(times, cuts), cuts[-1]-times,
            len(batch_times)*np.diff(cuts))
    rate_bounds = [(np.log(1e-12), np.log(1e3))]*len(rates)
    bounds = [*rate_bounds, (0.0, 0.995), (np.log(1e-7), np.log(1e3))]
    fits = []
    for alpha, tau in ((0.20, 10), (0.60, 200), (0.70, 2000), (0.30, 20000)):
        start = np.r_[np.log(rates*(1-alpha)), alpha, -np.log(tau)]
        fit = minimize(hawkes_objective, start, args=args, jac=True,
                       method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 1000, "ftol": 2e-13, "gtol": 2e-5})
        fits.append(fit)
    fit = min(fits, key=lambda candidate: candidate.fun)
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"Hawkes fit did not converge: {fit.message}")
    rates = np.exp(fit.x[:-2])
    alpha, beta = float(fit.x[-2]), float(np.exp(fit.x[-1]))
    return rates, alpha, beta, {
        "training_nll_batches": float(fit.fun), "converged_starts": sum(bool(f.success) for f in fits),
        "nll_by_start": [float(f.fun) for f in fits], "alpha": alpha,
        "beta_per_us": beta, "baseline_rates_per_us": rates.tolist(),
    }


def hawkes_expected_bins(edges, cuts, rates, marks, alpha, beta):
    """Integrate the mean intensity and expected execution counts on the native grid."""
    if not np.isin(cuts, edges).all():
        raise ValueError("Release clock boundaries must be on the native grid.")
    band = band_index(edges[:-1], cuts)
    widths = np.diff(edges)
    speed = beta*(1-alpha)
    state = 0.0
    mass = np.empty(len(widths))
    for i, (width, bg) in enumerate(zip(widths, rates[band], strict=True)):
        z = speed*width
        survival = np.exp(-z)
        span = -np.expm1(-z)/speed
        # Integral of (1 - exp(-speed*t))/speed has a finite limit at zero.
        integrated_span = (width*width*(0.5 - z/6 + z*z/24 - z**3/120)
                           if z < 1e-3 else (width-span)/speed)
        mass[i] = bg*width + alpha*beta*(state*span + bg*integrated_span)
        state = state*survival + bg*span
    return mass * marks[band]


def acd_parameters(x):
    omega, shape = np.exp(x[[0, 3]])
    past_gap = .995 * special.expit(x[1])
    past_mean = (.995-past_gap) * special.expit(x[2])
    return omega, past_gap, past_mean, shape


def acd_objective(x, gaps_by_event, terminal):
    omega, a, b, k = acd_parameters(x)
    initial = omega/(1-a-b)
    log_scale = -special.gammaln(1+1/k)
    result = 0.0
    for gaps, censor in zip(gaps_by_event, terminal, strict=True):
        psi = np.r_[initial, lfilter([1], [1, -b], omega+a*gaps, zi=[b*initial])[0]]
        log_relative_gap = np.log(gaps)-np.log(psi[:-1])-log_scale
        result += (np.log(psi[:-1]) + log_scale - np.log(k)
                   - (k-1)*log_relative_gap + np.exp(k*log_relative_gap)).sum()
        result += np.power(censor/(psi[-1]*np.exp(log_scale)), k)
    return float(result)


def fit_acd(batch_times, cuts, rates):
    clock = np.r_[0, np.cumsum(rates*np.diff(cuts))]
    clock_times = [np.interp(t, cuts, clock) for t in batch_times]
    gaps = [np.diff(t) for t in clock_times]
    censor = [clock[-1]-t[-1] for t in clock_times]
    if any(np.any(g <= 0) for g in gaps) or min(censor) < 0:
        raise ValueError("Invalid duration or censoring in the release clock.")
    fits = []
    bounds = [(-14, 6), (-14, 14), (-14, 14), (np.log(.12), np.log(5))]
    mean_gap = np.concatenate(gaps).mean()
    for a, b, shape in ((.15, .70, .65), (.3, .3, 1), (.05, .9, .9), (.35, .55, .4)):
        start = np.array([np.log(mean_gap*(1-a-b)), special.logit(a/.995),
                          special.logit(b/(.995-a)), np.log(shape)])
        fit = minimize(acd_objective, start, args=(gaps, censor), method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 650, "ftol": 2e-13, "gtol": 1e-5})
        fits.append(fit)
    fit = min(fits, key=lambda candidate: candidate.fun)
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"ACD fit did not converge: {fit.message}")
    return acd_parameters(fit.x), clock, {
        "training_nll_duration_clock": float(fit.fun),
        "converged_starts": sum(bool(f.success) for f in fits),
        "nll_by_start": [float(f.fun) for f in fits],
        "terminal_gaps_in_likelihood": len(censor),
    }


def fit_first_arrival(elapsed, support):
    """Fit a lognormal first wait conditional on occurring in the observed window."""
    log_t = np.log(elapsed)
    end = np.log(support)

    def objective(x):
        loc, log_scale = x
        scale = np.exp(log_scale)
        z = (log_t-loc)/scale
        upper = (end-loc)/scale
        log_cdf = special.log_ndtr(upper)
        log_density = -0.5*z*z - log_scale - log_t - 0.5*np.log(2*np.pi) - log_cdf
        inv_mills = np.exp(-0.5*upper*upper - 0.5*np.log(2*np.pi) - log_cdf)
        return -log_density.sum(), np.array([
            -(z + inv_mills).sum()/scale,
            -(z*z-1 + upper*inv_mills).sum(),
        ])

    start = [log_t.mean(), np.log(max(log_t.std(), .05))]
    fit = minimize(objective, start, jac=True, method="L-BFGS-B",
                   bounds=[(-25, 25), (-4, 3)])
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"First-arrival fit did not converge: {fit.message}")
    return float(fit.x[0]), float(np.exp(fit.x[1]))


def acd_expected_bins(edges, cuts, marks, clock, acd, first, paths, seed):
    """Exact first-arrival probabilities and simulated subsequent batch arrivals."""
    loc, sigma = first
    omega, a, b, shape = acd
    mean = omega/(1-a-b)
    innovation_scale = np.exp(-special.gammaln(1+1/shape))
    end_cdf = special.ndtr((np.log(edges[-1]-edges[0])-loc)/sigma)
    log_elapsed = np.r_[-np.inf, np.log(edges[1:]-edges[0])]
    first_mass = np.diff(special.ndtr((log_elapsed-loc)/sigma)/end_cdf)
    rng = np.random.default_rng(seed)
    u = rng.random(paths)
    t_first = edges[0] + np.exp(loc + sigma*special.ndtri(u*end_cdf))
    current = np.interp(t_first, cuts, clock)
    clock_edges = np.interp(edges, cuts, clock)
    psi = np.full(paths, mean)
    later = np.zeros(len(edges)-1)
    iterations = 0
    while len(current):
        gap = psi*rng.weibull(shape, len(current))*innovation_scale
        next_time = current+gap
        keep = next_time <= clock[-1]
        current = next_time[keep]
        psi = omega+a*gap[keep]+b*psi[keep]
        bins = np.minimum(np.searchsorted(clock_edges, current, side="right")-1, len(later)-1)
        later += np.bincount(bins, minlength=len(later))
        iterations += 1
        if iterations > 100000:
            raise RuntimeError("ACD simulation failed to reach the window end.")
    return (first_mass + later/paths)*marks[band_index(edges[:-1], cuts)], iterations
