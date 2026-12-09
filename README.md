# Expected Shortfall as a Spectral Risk Measure

**Theoretical Analysis and Applications**: Bachelor's thesis in Economathematics, Karlsruhe Institute of Technology (KIT), Institute for Stochastics, 2026. Supervisor: Prof. Dr. Nicole Bäuerle.

📄 [Read the thesis (PDF)](Expected_Shortfall_Spectral_Risk_Measure.pdf)

## Summary

Value at Risk (VaR) says where the tail starts but not how bad losses are beyond it, and it is not subadditive. Expected Shortfall (ES) fixes both problems. This thesis treats ES as a member of the class of **spectral risk measures** (coherent, law-invariant, comonotonic additive) and turns the theory into a simulation-based estimator that is tested on real market data.

**Theory**
- Quantiles, VaR and its limitations (including a worked counterexample to subadditivity)
- Coherent risk measures, comonotonic additivity, capacities and the Choquet integral
- Kusuoka representation: every spectral risk measure is an integral of VaR against a risk spectrum; ES corresponds to the spectrum `φ_λ(u) = (1/λ)·1[0,λ](u)`

**Application**
- For the power distortion `F(u) = uⁿ`, the spectral risk measure equals the negative expected maximum of `n` i.i.d. copies of the loss variable, `ϱ(X) = −E[max(X₁,…,Xₙ)]`, which can be estimated by Monte Carlo
- The estimator is applied to daily S&P 500 log-returns (2016–2026) at tail probability `λ = 0.025`, with `n ∈ {1, 2, 5, 10, 20, 50}` and `M = 1000` Monte Carlo replications
- Two sampling approaches are compared: **nonparametric bootstrap** and **parametric simulation** from fitted Normal, Student-t, Laplace and Logistic distributions (maximum likelihood)
- A heuristic link between the two views is derived: `ES_λ ≈ E[max(X₁,…,Xₙ)]` with `n ≈ 2/λ − 1`

## Key findings

- The distorted ES decreases as `n` grows and eventually turns negative. This is not a rise in risk: the maximum shifts the distribution toward larger returns, so even the worst 2.5% of the distorted sample are positive returns.
- The numerical value depends on the assumed distribution, especially for larger `n`. In this sample the **Student-t** fit gives estimates closest to the empirical ES, consistent with its heavy tails.
- For `n = 20` the Monte Carlo estimates concentrate tightly around their mean (about −0.007 under both the bootstrap and the Student-t model), which supports using the probabilistic representation for numerical approximation.

## Repository contents

```
├── Expected_Shortfall_Spectral_Risk_Measure.pdf   # full thesis
├── es_spectral_risk.py                            # Python implementation (Appendix A.2)
├── requirements.txt
├── figures/                                       # plots produced by the script (optional)
└── README.md
```

## Running the code

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python es_spectral_risk.py
```

`requirements.txt`:

```
numpy
scipy
matplotlib
yfinance
```

- Market data (`^GSPC`, 2016-01-01 to 2026-01-01) is downloaded when the script runs via `yfinance`, so no data files are stored in this repository.
- The script prints the empirical ES, the bootstrap and parametric Monte Carlo estimates (mean, standard deviation, standard error) for each `n`, and shows the figures from Chapter 3.
- The full run can take several minutes because every estimate repeats `M = 1000` simulations.
- A fixed seed (`np.random.seed(42)`) is set at the top of the script so runs are reproducible. Small differences can still appear if Yahoo Finance revises the historical prices.

**Main functions**

| Function | Purpose |
|---|---|
| `expected_shortfall(x, lam)` | Empirical ES from Definition 2.20 |
| `distorted_sample(x, n)` | Bootstrap version of `max(X₁,…,Xₙ)` |
| `monte_carlo_distorted_es_bootstrap(...)` | Monte Carlo ES estimate, bootstrap approach |
| `distorted_sample_parametric(...)` | Same construction from a fitted distribution |
| `monte_carlo_distorted_es_parametric(...)` | Monte Carlo ES estimate, parametric approach |

## Limitations and extensions

- Daily returns are treated as an i.i.d. sample, so volatility clustering and serial dependence are not modeled.
- Only the power distortion `uⁿ` is studied on one dataset (S&P 500).
- Natural extensions: other distortion functions and spectra, other assets, time-series models for the returns, and backtesting.

## Selected references

- Acerbi, C. and Tasche, D. (2002). *On the Coherence of Expected Shortfall.* Journal of Banking & Finance 26(7).
- Artzner, P., Delbaen, F., Eber, J.-M. and Heath, D. (1999). *Coherent Measures of Risk.* Mathematical Finance 9(3).
- Kusuoka, S. (2001). *On Law Invariant Coherent Risk Measures.* Advances in Mathematical Economics 3.
- Rockafellar, R. T. and Uryasev, S. (2002). *Conditional Value-at-Risk for General Loss Distributions.* Journal of Banking & Finance 26(7).

The full reference list is in the thesis.

## Author

Gabriel Schiffner, B.Sc. Economathematics, KIT.

© 2026 Gabriel Schiffner. All rights reserved.