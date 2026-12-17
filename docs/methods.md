# Methodology and implementation settings

The underlying mark comes from the OptionsDX chain. Cboe closes enter only the retrospective sensitivity analysis.

The project compares SPX delta-hedging methods using daily option quotes and
fixed-contract historical trade paths. The main question is whether fitting a
local-volatility surface improves realized hedge errors relative to Black delta.

The calculation has three stages: estimate daily carry and calibrate the
surface, calculate hedge positions from that date's information, then account
for each position over its holding period. Data preparation is described in
[Market Data and Preparation](data.md).

## Andreasen–Huge calibration

Andreasen–Huge (AH) is the main surface model. It fits normalized call prices
expiry by expiry on a finite strike grid. With normalized strike $z=K/F(T)$
and call price $c=C/(DF)$, the normalized Dupire equation gives local variance as

$$
a(z,T)=\frac{2c_T(z,T)}{z^2c_{zz}(z,T)}.
$$

The fit uses the original quote half-spreads and regularization. Calibration
residuals are reported in both option price units and half-spread units, so
pricing errors can be compared with the width of the observed quotes.

The proxy volatility parameters used by the optimizer are separate from the
local volatility recovered from price derivatives. The notebook shows the
recovered local volatility, together with implied volatility and total variance.

A Gaussian variance blend is used near the short end of the hedge diffusion.
This changes the diffusion relative to the native AH price surface. The
[validation study](validation.md) compares the resulting prices and Greeks
under numerical refinements.

## Numerical settings

The frozen historical configuration uses the following settings. Spatial widths
are half-widths in log normalized state or strike.

| Component | Setting |
| --- | --- |
| AH calibration grid | 8,000 intervals, half-width 1.0 |
| AH controls | At most 31 log-volatility controls per expiry; smoothing weight 1.0 |
| Proxy volatility bounds | 0.005 to 3.0; at most 300 optimizer evaluations |
| Short-end variance blend | Gaussian radius 0.0005; weight $(1-t/T_1)^2$ before the first fitted maturity |
| Backward pricing grid | 24,000 intervals, half-width 0.75 |
| Time stepping | Nominal 128 steps per day; midpoint Crank–Nicolson with Rannacher startup, maturity breaks and grading toward zero |
| Smile checks | Four fine cells; delta tolerance 0.0005; slope tolerances 0.01 absolute and 0.05 relative |
| Empirical correction | Up to 60 past entry dates; at least 10 dates and 60 rows; condition limit $10^8$ |
| Funding and hedge fee | 5% lending and borrowing; 1 bp of traded hedge notional in the fee scenario |

The [historical configuration](../config/history_2013_2023.json) records these
values. The completed cache's `freeze.json` is authoritative for the saved run.
Changing the current configuration creates a different numerical experiment;
it does not change a saved result. The [README](../README.md#backward-pricing-and-greeks)
gives the normalized backward equation and Greek transformations.
[Validation](validation.md) reports refinement results rather than treating
these grid sizes as an accuracy guarantee.

## Independent total-variance surface

The diagnostic comparison starts from quote-implied total variance,
$w(y,T)=\sigma_{\mathrm{imp}}(y,T)^2T$, where $y=\log(K/F)$.
PCHIP interpolates across log-moneyness and linear interpolation joins expiries.
Evaluation stays within contiguous valid quote segments and expiry support.

This construction examines the sensitivity of volatility derivatives to an
independent interpolation choice. It is unconstrained and can retain negative
calendar derivatives or densities. Invalid local-variance values remain
unavailable. It has not been accepted as an alternative hedge diffusion.

### Constrained SSVI comparison

A separate SSVI fit provides a constrained total-variance surface. The
original PCHIP comparison remains available so its failures can still be inspected.
SSVI uses one ATM total-variance value per expiry, with a common skew parameter
$\rho$ and shape parameter $\eta$:

$$
w(y,\theta)=\frac{\theta}{2}
\left[1+\rho\varphi(\theta)y+
\sqrt{(\varphi(\theta)y+\rho)^2+1-\rho^2}\right],
\qquad \varphi(\theta)=\frac{\eta}{\sqrt{\theta(1+\theta)}}.
$$

ATM variance is nondecreasing and joined linearly in time, with $\theta(0)=0$.
Time derivatives are one-sided at the fitted expiry
pillars. Evaluation stops at the last fitted expiry. The short end and wings
follow the fitted model; they do not acquire additional quote support.

The constructor requires $|\rho|<1$, $\eta\geq0$ and
$\eta^2(1+|\rho|)<4$. This enforces the sufficient butterfly conditions
$\theta\varphi(\theta)(1+|\rho|)<4$ and
$\theta\varphi(\theta)^2(1+|\rho|)<4$ for every positive $\theta$.
Also, $\partial_\theta(\theta\varphi)/\varphi=1/[2(1+\theta)]$;
together with nondecreasing ATM variance, this satisfies the calendar condition.
These are the sufficient SSVI conditions in Gatheral and Jacquier,
[Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646),
Theorems 4.1 and 4.2 and equation 4.5.

Calibration minimizes price errors in original quote half-spread units. Every
checked source midpoint enters the fit. Quotes are neither clipped nor removed
to improve the result. Invalid IVs affect initialization availability, and their
statuses remain in the exported observations. Closed-form $w_y$, $w_{yy}$ and
$w_T$ feed the existing Dupire calculation.

The explorer includes the saved June 19, 2015 SSVI comparison only on that date.
Its measured quote-fit differences are retained as diagnostics. SSVI was not a
hedge method in the frozen historical experiment.

## Hedge rules

| Method | Calculation |
| --- | --- |
| Black | Spot delta at market-implied IV, with that IV held fixed |
| AH PDE | Delta from backward pricing under the saved local-variance function |
| Surface sticky strike | Fitted IV held fixed at the strike |
| Surface sticky delta | Frozen normalized forward-call-delta smile |
| LV smile | Hull–White local-volatility smile approximation |
| Empirical MV | Past-data quadratic correction to Black delta |
| Unhedged | Zero index position |

The smile corrections use Black-formula vega evaluated at the relevant IV.
The selected June parallel quote-IV calibration shocks and PDE repricing are
documented in [validation](validation.md). They do not change these hedge rules.

The empirical minimum-variance model fits a quadratic Black-delta correction
without an intercept, separately by root and option kind. It uses a fixed
rolling window. A training observation is admitted only when its outcome
endpoint is strictly earlier than the prediction timestamp. Warm-up, rank and
conditioning failures remain visible in coverage.

## Historical hedge paths

The same option contract is held for 1, 5 or 10 reference sessions. The default
holding/rebalance pairs are 1/1, 5/1, 5/5, 10/1 and 10/5. Each rebalance uses
current-date quotes, carry and surface estimates.

The option position is short. The midpoint scenario uses midpoint entry and
exit marks. Spread scenarios enter at bid and close at ask; the hedge-fee
scenario also charges 1 bp of traded hedge notional. The account includes
funding, rebalancing and liquidation.

The completed study stores daily models, selections and outcomes separately.
The two notebooks read these caches without invoking the producer.

## Performance measures

Candidate and Black hedges are paired on the same option entries. Gain is

$$
\mathrm{Gain}=1-
\frac{\sum_i P_{i,\mathrm{candidate}}^2}
     {\sum_i P_{i,\mathrm{Black}}^2}.
$$

Positive Gain means lower squared hedge error than Black. These errors are
measured around zero, so mean error contributes alongside dispersion. RMS
error, MAE and mean P&L describe additional parts of the outcome.

Pairwise comparisons use the entries available to each candidate and Black.
The common-entry comparison restricts every method to the same intersection.
Results are also grouped by maturity, moneyness, delta and year.

## Uncertainty and evaluation scope

The bootstrap resamples whole entry dates, using mean block lengths of 10, 20
and 40 sessions. Contracts entered on the same date remain together, and date
blocks allow for dependence from overlapping holding periods.

September and October 2023 were examined during development. The full-history
study is therefore retrospective. Past-only empirical estimation prevents
future outcomes from entering an individual fit, but it does not make the
historical sample an untouched final test set.
