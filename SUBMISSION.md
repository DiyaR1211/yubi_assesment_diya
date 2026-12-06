# Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Diya Raghuvanshi

Institution & Roll Identifier: VIT Bhopal University | 23BCE10010

GitHub Repository Link: https://github.com/DiyaR1211/yubi_assesment_diya

Target Commit Hash: d36220c676337179dc25e6ceb963f02fb1348b49

## 1. Problem Definition
Illiquid bonds rarely trade, so fair value is unobservable and quotes are stale. The task is a point price plus an interval with honest coverage (a 90% interval contains the outcome about 90% of the time), wider where information is poor, and valid under regime shifts. True values are unknowable in real data, so I generate synthetic bonds with a known latent value and verify calibration instead of asserting it.

## 2. Solution Approach with usecase
A trader marking an illiquid book:
1. Submits bond features (rating, sector, maturity, coupon, issue size, staleness, trade count); malformed rows are rejected, never imputed.
2. Receives a point price, a 90% price interval, a liquidity bucket and an out-of-distribution flag.
3. Treats wide or flagged bonds as low-confidence marks.
4. In a live stream, realised trades feed Adaptive Conformal Inference (ACI), which widens intervals as misses accumulate.

Trade-offs: modelling spreads, not prices (rate-robust; a monotone map keeps coverage identical in price space); conformal over Bayesian (distribution-free guarantee, but assumes exchangeability); Mondrian buckets (per-bucket coverage, fewer points each, global fallback below 50); ACI (restores coverage, but much wider intervals).

## 3. User Interface Design
No GUI: a CLI (`python -m src.main`) writes `reports/report.html` with tables and plots.

## 4. System Architecture & Technical Approach
Observed spread = latent value + noise that grows with illiquidity and staleness. Point model μ(x): gradient boosting on log spread, trained on bonds that traded. Scale model σ(x): a second booster on 5-fold out-of-fold residuals. On a disjoint calibration set, score s = |y−μ|/σ; q is the ⌈(n+1)(1−α)⌉-th smallest score per bucket; interval μ±qσ. Price = coupon annuity plus principal, discounted at a Nelson-Siegel curve plus spread. ACI: α(t+1) = α(t) + γ(α − err(t)) over a 400-score rolling pool. Boosting handles nonlinearity and the categorical sector, trains in seconds and predicts vectorised.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (tested): lower ≤ point ≤ upper in spread and price; finite outputs; same seed gives identical output; disjoint train/calibration/test IDs; coverage ≥ 1−α within tolerance but not wastefully wide; smaller α widens intervals; illiquid buckets are wider; price-space coverage equals spread-space coverage; par bonds price at 100; price decreases in spread; (n+1) quantile, infinite when n is too small. Prediction is read-only after fit, so there is no shared mutable state.

Edge cases (152 tests): unseen sector, maturities of 0.1 and 60 years, 5-bond calibration set, NaN/inf/negative/duplicate/missing/empty input, train–calibration overlap, too few labels, predict before fit, thin buckets, stress ramp.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Docker Python 3.12.7 (laptop 3.14.5), numpy 2.5.4, scikit-learn 1.9.1, 4 cores, Windows 11, seed 0, 20,000 synthetic bonds split 50/25/25 (56% labelled), 6,000-bond stress stream.
- Coverage at 80/90/95%: 78.7/89.0/94.4%.
- Worst bucket at 90%: ours 87.5%, plain conformal 76.3%, Gaussian 73.5%.
- Interval score at 90%: ours 125.7, plain 177.0, Gaussian 181.1.
- 10 seeds × 5,000 bonds: 90.2% ± 2.0%.
- Stress, last quarter: static 3.9%, ACI 89.8% (width 317.6 vs 81.8 bp).
- Price MAE vs latent: GBM 0.552, ridge 0.637.
- Throughput about 30,000 bonds/s; single-bond latency p50/p95/p99 44/58/73 ms; full pipeline 103 s.

## 7. Trade-Off Analysis & Scalability Limits
Never-traded bonds are under-covered because labels exist only where trades printed (selection bias); weighted conformal is the next step. At 10× scale: single-bond latency is dominated by scikit-learn call overhead (micro-batch, or export the trees to a compiled runtime); booster and 5-fold fits grow linearly (subsample, warm-start); ACI re-sorts its pool each step (use a sorted structure). ACI widening is the price of shift robustness.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic chat) for design, code and tests; VS Code and Docker Desktop for verification.
1. Flawed test: Claude's first quantile-index test also passed with the naive ⌈n(1−α)⌉ index, because the chosen n made both formulas agree. A mutation check exposed it. Fix: parametrised n plus exact cases (n=10 gives 10.0, naive 9.0) and infinity for n=4.
2. Corrupted code: pasting split `c, m = ..., ...` in `model.py`, and the first repair dropped the `return`, so `predict()` returned None (`AttributeError: NoneType`). I restored the return and split the assignment.
3. Unverified numbers: Claude quoted a ~20 s runtime and 89.7% seed coverage from its sandbox. I measured 103 s and 90.2% ± 2.0% and used only those.
