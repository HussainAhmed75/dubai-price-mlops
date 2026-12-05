# Dubai home prices — from a notebook model to a running ML system

**Try it live:** _Hugging Face Space link goes here_ · the demo serves a frozen copy of the model and of its market
history (as of 2026-11-03); the system in this repo refreshes that history daily.

**What it does:** you describe a home in Dubai (area, size, bedrooms, off-plan or ready) and get a price
estimate with an 80% range. Behind it is a LightGBM model trained on 896,825 official
Dubai Land Department sales, wrapped in the pieces a real ML product needs: a training pipeline, experiment
tracking, a release gate, an API, a web app, monitoring and automatic retraining, all in Docker.

```text
POST /predict  {"area": "Business Bay", "property_type": "Unit", "reg_type": "Ready", "area_sqm": 75, "rooms": 1}
-> price AED 1,381,000   80% range AED 1,196,000 – 1,595,000   (model v2, market history as of 2026-11-03)
```

![app](docs/screenshots/ui_price.png)

## In 30 seconds

* **Accuracy:** replayed over 276,531 real sales in 2025-26, the deployed policy has a median error
  of **6.03%** (about AED 79,823 on a typical sale of
  AED 1,337,352). The hand-made *building rule* it replaces beat it in none of the
  22 months.
* **What I learned by measuring, not guessing** (details below):
  1. A model left alone decays fast: trained once and never updated, its median error over 2025-26 was
     10.91%. Both fixes help, and they add up: monthly retraining
     alone gives 6.37%, a daily refresh of the market history alone gives
     6.80%, and doing both gives 6.03%.
  2. My error-based alarm fired only once, and late, so retraining runs on a schedule.
  3. A newer model is not automatically better, but a small loss can be pure training noise. The release gate
     accounts for both.
* **MLOps shown:** pipeline + MLflow registry, champion/challenger gate with a bootstrap interval, FastAPI
  serving with hot-swap, monitoring (error, interval coverage, drift), restart-safe scheduler, 23 tests,
  GitHub Actions CI that trains in a container and calls the API.

## The findings

![replay](docs/replay.png)

I replayed 22 months (2025-01 to 2026-10): each month's sales were fed in as if they had just
been registered. Same model settings in every policy.

| Policy | Models trained | Median error | Within ±10% | Median error in AED |
|---|---|---|---|---|
| Trained once, market history never refreshed | 1 | 10.91% | 46.5% | 140,073 |
| Trained once, history refreshed daily | 1 | 6.80% | 65.4% | 90,330 |
| Retrain when the monitor asks | 2 | 6.56% | 66.9% | 86,664 |
| Retrain monthly, history frozen between retrains | 22 | 6.37% | 68.0% | 84,093 |
| **Retrain monthly + daily history refresh (deployed)** | 22 | **6.03%** | 70.1% | 79,823 |

Differences with 95% intervals (months resampled, because errors within a month move together):
daily refresh vs none -4.11 pts (-4.98 to -3.17);
monthly retraining vs none -0.77 pts (-1.03 to -0.59).

**1. Stale market history is the silent killer, and retraining alone does not fix it.** The model reads averages such as "price per m² in this area
over the past year" and "the whole market over the past 30 days". If those tables are frozen when the model is
trained, every month of price growth becomes error. An early version of this project served frozen tables
while evaluating with fresh ones, which hid the problem. Now a daily `refresh-features` job rebuilds the tables
without retraining, and the replay measures both versions.

**2. Retrain on a schedule; don't wait for the alarm.** The trained-once model became worse than the building
rule from 2026-04 on (7 of 22 months). My retrain trigger
(error more than 1 point above the error measured at training)
fired once, after 2026-05, when the error had already reached 8.20%.
The threshold was set before the replay and not tuned on it. Training takes under a minute, so the scheduler
retrains every 30 days and the gate decides what goes live.

**3. Newer is not always better, and small losses can be noise.** In the real run, v2 (one month newer) had a
median error 0.26 pts higher than v1 on the same 7,814 unseen sales,
95% interval 0.17 to 0.39. Retraining the *same* data with only a different
random seed moves the error between 6.46% and 6.75% on that window
(`results/seed_check.json`). So the gate only rejects a challenger whose whole interval is more than
0.19 pts worse (a margin measured on an independent 2024
window). v2 was within the noise and went live, but only just: its interval started at 0.17.
Averaged over the four seeds, the two training windows score the same (6.60% vs 6.59%), so
"within noise" is the right verdict; the single-seed gate reached it narrowly. On that window the seed-to-seed
spread was larger than in June 2024, so the margin is optimistic. The next step is to average several seeds per
model, which shrinks this noise instead of guessing its size.

**Drift:** measured with PSI on *relative* prices (area vs market) and the mix of homes. On raw price levels it
alerted every single month just because the whole market rose. On relative prices it alerted in
16 of 22 months, mostly because some areas moved faster than the market. It is
reported, not used to trigger retraining.

## How it works

```text
 raw DLD file -> prepare -> train -> gate -> registry.json -> API (FastAPI) -> web app (Streamlit)
                   |          |        |                       ^      |
                   |          +--> MLflow (runs, metrics, model versions, 'champion' alias)
                   +-----> refresh-features (daily) ----------+      +--> prediction log -> inputs report
                   +-----> monitor (monthly: error, coverage, drift) -> scheduler retrains every 30 days
```

| Part | What it does | File |
|---|---|---|
| Features | Market-history features that only use sales from earlier days | `src/dubai_mlops/features.py` |
| Training | Fits on everything before a cutoff; scores the last 30 days with a fit that never saw them; builds the 80% range | `src/dubai_mlops/train.py` |
| Serving history | Freezes the history tables for a date, so the API builds the same features as training; refreshed daily | `snapshot.py`, `serving.py` |
| Release gate | Champion vs challenger on sales neither saw; paired bootstrap + training-noise margin | `src/dubai_mlops/promote.py` |
| API | `/predict`, `/predict/batch`, `/areas`, `/model`, `/health`, `/metrics`; swaps model and history atomically | `api/main.py` |
| Monitoring | Monthly error vs the error at training, building rule, interval coverage, drift; live-input report | `monitor.py`, `jobs.py` |
| Scheduler | Hourly check, state kept in the registry: daily refresh, retrain every 30 days; survives restarts | `src/dubai_mlops/jobs.py` |
| Replay | Re-lives 2025-26 to compare policies | `src/dubai_mlops/simulate.py` |
| Tests | Leakage, training/serving parity, gate, scheduler, API | `tests/` |
| CI | Lint, tests, build 3 images, train inside a container, call the API | `.github/workflows/ci.yml` |

**Words used here:**
*DLD* = Dubai Land Department, which publishes every registered sale.
*Building rule* = the baseline: average price per m² of past sales in the same building (then project, then area).
*MdAPE* = median absolute % error between predicted and real sale price.
*80% range* = split-conformal interval: built from the model's errors on recent unseen sales so that about 80% of
real prices fall inside.
*PSI* = population stability index, a score of how much a feature's distribution moved (above 0.25 = large).
*Champion / challenger* = the model in production / a newly trained one competing to replace it.

## Run it

Needs Docker Desktop and the data file
([`dld_sales_transactions.parquet` on Kaggle](https://www.kaggle.com/datasets/tomasgrygar/dubai-real-estate-sales-transactions))
saved in `data/raw/`.

```bash
docker compose up -d --build                     # MLflow :5000 · API :8000 · app :8501
docker compose run --rm pipeline prepare         # clean + features (~20 s)
docker compose run --rm pipeline train           # candidate model (~1 min)
docker compose run --rm pipeline promote         # release gate
docker compose run --rm pipeline refresh-features
docker compose run --rm pipeline monitor         # last full month: error, coverage, drift
docker compose --profile scheduler up -d         # optional: keeps it all up to date on its own
docker compose run --rm pipeline simulate        # optional: the 2025-26 replay (~20 min)
```

Open http://localhost:8501 (app), http://localhost:8000/docs (API), http://localhost:5000 (MLflow).
Tests run without the big file: `pip install -r requirements/dev.txt && pytest -q`
(they use a small real extract in `tests/fixtures/`).

## Design choices

* **No leakage, proven by tests:** one test rebuilds the features by brute force; another changes every future
  price and checks that no past feature moves.
* **No training/serving skew:** the API never re-implements features; it reads tables built by the same code, and
  a test checks the API's row equals the training row for every sale on a given day.
* **Fair comparisons only:** a champion is never scored on sales it trained on (the code refuses).
* **Reproducible:** deterministic LightGBM; the same cutoff gives the same model inside and outside Docker; every
  model stores a fingerprint of its training rows.
* **Lean images:** one multi-stage Dockerfile, three targets (`pipeline`, `api`, `app`), non-root, health checks.

## Limits

* It prices a typical sale for an area/project; it cannot see floor, view or condition.
* One replay on one market: the intervals cover which months/sales occur, not every source of uncertainty.
* The drift check and the five policies were designed while looking at the same 2025-26 period they are scored
  on; only the gate margin comes from an earlier, separate window. A fully clean test needs a later period.
* The replay assumes yesterday's sales are known today. If DLD publishes with a delay, real errors will be higher.
* Training noise is handled with a margin; averaging several seeds per model would reduce it further.
* The scheduler is a small loop; at a company this job would live in Airflow, Prefect or a cloud scheduler, and new
  DLD files would arrive automatically.

## License

Code: MIT. Data: CC BY 4.0, Dubai Real Estate Data (dubairealestatedata.com), based on Dubai Land Department open
data; `tests/fixtures/dld_sample.parquet` is a small extract of it.

Built by **Hussain Ahmed** · [GitHub](https://github.com/HussainAhmed75) · [Kaggle](https://www.kaggle.com/hussianahmed)
· the modelling study behind it: [dubai-property-price-model](https://github.com/HussainAhmed75/dubai-property-price-model)
