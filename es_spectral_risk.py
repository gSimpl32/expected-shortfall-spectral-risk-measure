import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from scipy import stats

np.random.seed(42)

# =====================================================
# S&P500 data set
# =====================================================

sp500 = yf.download(
    "^GSPC",
    start="2016-01-01",
    end="2026-01-01",
    auto_adjust=True
)

returns = np.log(sp500["Close"] / sp500["Close"].shift(1))
returns = returns.dropna()

X = returns.values.flatten()
N = len(X)

lam = 0.025
n_values = [1, 2, 5, 10, 20, 50]

# =====================================================
# Expected Shortfall according to Definition 2.17
# =====================================================

def expected_shortfall(x, lam):

    q = np.quantile(x, lam)

    indicator = x < q

    EX = np.mean(x * indicator)

    p = np.mean(indicator)

    ES = -(EX + q * (lam - p)) / lam

    return ES


original_ES = expected_shortfall(X, lam)

print("--------------------------------")
print("Original Expected Shortfall")
print("--------------------------------")
print(f"{original_ES:.6f}")

# =====================================================
# Bootstrap section
# =====================================================

def distorted_sample(x, n):

    copies = np.column_stack([
        np.random.choice(x, size=len(x), replace=True)
        for _ in range(n)
    ])

    return np.max(copies, axis=1)


def monte_carlo_distorted_es_bootstrap(x, n, lam, M=1000):

    es = np.empty(M)

    for m in range(M):

        Z = distorted_sample(x, n)

        es[m] = expected_shortfall(Z, lam)

    return es.mean(), es.std(ddof=1), es.std(ddof=1)/np.sqrt(M), es

# =====================================================
# Gaussian histogram function
# =====================================================

def plot_gaussian_histogram(sims, estimate, title, bins=30):

    plt.figure(figsize=(8, 5))

    plt.hist(
        sims,
        bins=bins,
        density=True,
        alpha=0.6,
        edgecolor="black",
        label="Monte Carlo ES estimates"
    )

    mu, sigma = stats.norm.fit(sims)

    x_grid = np.linspace(
        np.min(sims),
        np.max(sims),
        500
    )

    normal_pdf = stats.norm.pdf(
        x_grid,
        loc=mu,
        scale=sigma
    )

    plt.plot(
        x_grid,
        normal_pdf,
        linewidth=2,
        label=f"Gaussian fit (μ={mu:.4f}, σ={sigma:.4f})"
    )

    plt.axvline(
        estimate,
        color="red",
        linewidth=2,
        label=f"MC Estimate = {estimate:.4f}"
    )

    plt.xlabel("Expected Shortfall")
    plt.ylabel("Density")
    plt.title(title)
    plt.grid(True)
    plt.legend()

    plt.show()


# =====================================================
# Student-t histogram function
# =====================================================

def plot_student_t_histogram(sims, estimate, title, bins=30):

    plt.figure(figsize=(8, 5))

    plt.hist(
        sims,
        bins=bins,
        density=True,
        alpha=0.6,
        edgecolor="black",
        label="Monte Carlo ES estimates"
    )

    df, loc, scale = stats.t.fit(sims)

    x_grid = np.linspace(
        np.min(sims),
        np.max(sims),
        500
    )

    student_t_pdf = stats.t.pdf(
        x_grid,
        df,
        loc=loc,
        scale=scale
    )

    plt.plot(
        x_grid,
        student_t_pdf,
        linewidth=2,
        label=f"Student-t fit (df={df:.2f})"
    )

    plt.axvline(
        estimate,
        color="red",
        linewidth=2,
        label=f"MC Estimate = {estimate:.4f}"
    )

    plt.xlabel("Expected Shortfall")
    plt.ylabel("Density")
    plt.title(title)
    plt.grid(True)
    plt.legend()

    plt.show()
    
bootstrap_estimates = []

print("\nBOOTSTRAP")
print("--------------------------------")

for n in n_values:

    estimate, mc_std, mc_se, sims = monte_carlo_distorted_es_bootstrap(
        X, n, lam
    )

    bootstrap_estimates.append(estimate)

    print(
        f"n={n:2d} "
        f"ES={estimate:.6f} "
        f"MC Std={mc_std:.6f} "
        f"MC SE={mc_se:.6f}"
    )

# =====================================================
# Histogram: Bootstrap n=20
# =====================================================

estimate, mc_std, mc_se, sims = \
    monte_carlo_distorted_es_bootstrap(
        X,
        20,
        lam
    )

plot_gaussian_histogram(
    sims,
    estimate,
    "Bootstrap Monte Carlo Distribution (n=20)"
)

# Bootstrap comparison figure

plt.figure(figsize=(8,5))

plt.plot(
    n_values,
    bootstrap_estimates,
    marker='o',
    linewidth=2,
    label="Bootstrap"
)

plt.axhline(
    original_ES,
    color='green',
    linestyle='--',
    label='Original ES'
)

plt.xlabel("Distortion Parameter n")
plt.ylabel("Expected Shortfall")
plt.title("Bootstrap Distorted Expected Shortfall")
plt.grid(True)
plt.legend()

plt.show()

# =====================================================
# Parametric section
# =====================================================

fits = {

    "Normal": (
        stats.norm,
        stats.norm.fit(X)
    ),

    "Student-t": (
        stats.t,
        stats.t.fit(X)
    ),

    "Laplace": (
        stats.laplace,
        stats.laplace.fit(X)
    ),

    "Logistic": (
        stats.logistic,
        stats.logistic.fit(X)
    )
}


def distorted_sample_parametric(dist, params, N, n):

    copies = np.column_stack([

        dist.rvs(*params, size=N)

        for _ in range(n)

    ])

    return np.max(copies, axis=1)


def monte_carlo_distorted_es_parametric(
        dist, params, N, n, lam, M=1000):

    es = np.empty(M)

    for m in range(M):

        Z = distorted_sample_parametric(dist, params, N, n)

        es[m] = expected_shortfall(Z, lam)

    return es.mean(), es.std(ddof=1), es.std(ddof=1)/np.sqrt(M), es


results = {}

for name, (dist, params) in fits.items():

    print()
    print("--------------------------------")
    print(name)
    print("--------------------------------")

    estimates = []

    for n in n_values:

        estimate, mc_std, mc_se, sims = \
            monte_carlo_distorted_es_parametric(
                dist, params, N, n, lam
            )

        estimates.append(estimate)

        print(
            f"n={n:2d} "
            f"ES={estimate:.6f} "
            f"MC Std={mc_std:.6f} "
            f"MC SE={mc_se:.6f}"
        )

    results[name] = estimates

# Comparison figure (all distributions)

plt.figure(figsize=(9,6))

for name, estimates in results.items():

    plt.plot(
        n_values,
        estimates,
        marker='o',
        linewidth=2,
        label=name
    )

plt.axhline(
    original_ES,
    color="black",
    linestyle="--",
    linewidth=2,
    label="Empirical ES"
)

plt.xlabel("Distortion parameter n")
plt.ylabel("Expected Shortfall")
plt.title("Distorted Expected Shortfall under Different Parametric Models")
plt.grid(True)
plt.legend()

plt.show()

# =====================================================
# Histogram: Parametric Student-t model, n=20
# =====================================================

dist, params = fits["Student-t"]

estimate, mc_std, mc_se, sims = \
    monte_carlo_distorted_es_parametric(
        dist,
        params,
        N,
        20,
        lam
    )

plot_student_t_histogram(
    sims,
    estimate,
    "Student-t Monte Carlo Distribution (n=20)"
)