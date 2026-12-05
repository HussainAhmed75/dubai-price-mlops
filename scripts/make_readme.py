"""Writes README.md. Every number comes from the JSON files in results/ (written by the
pipeline) or configs/params.yaml; scripts/verify_numbers.py checks that."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
R = lambda n: json.loads((ROOT / "results" / n).read_text())
P = yaml.safe_load((ROOT / "configs" / "params.yaml").read_text())

rep = R("replay_2025_2026.json")
S = rep["summary"]
months = rep["months"]
dec = rep["decisions"][0]
v1, v2 = R("model_v1_meta.json"), R("model_v2_meta.json")
mon = R("monitor_2026-10_v1.json")
hist = R("registry_history.json")["history"]
v2_dec = [h for h in hist if h["version"] == "v2" and h["event"] in ("promoted", "rejected")][0]
seed = R("seed_check.json")
ex = R("example_prediction.json")
D = S["differences_pct_points"]
n_months = len(months)
first_frozen_worse = next(m["month"] for m in months if m["frozen"] > m["building_rule"])
trigger_rec = next(m for m in months if m["month"] == dec["after_month"])
oct_seeds = [seed[f"to_oct04_seed{k}"] for k in (42, 1, 2, 3)]
f2 = lambda x: f"{x:.2f}"
ci = lambda k: f"{D[k]['ci95'][0]:+.2f} to {D[k]['ci95'][1]:+.2f}"
pol = {k: S[k] for k in ("frozen_no_refresh", "frozen", "triggered", "monthly_no_refresh", "monthly")}
aed = S["median_abs_error_aed"]
q, r = ex["request"], ex["response"]

import subprocess  # noqa: E402
import sys  # noqa: E402

n_tests = sum(1 for line in subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                                           capture_output=True, text=True).stdout.splitlines() if "::" in line)
conf_pct = round(P["promotion"]["confidence"] * 100)
derived = {"n_months": n_months, "oct_seed_min": min(oct_seeds), "oct_seed_max": max(oct_seeds),
           "n_tests": n_tests, "confidence_pct": conf_pct}
(ROOT / "results" / "readme_derived.json").write_text(json.dumps(derived, indent=1))

oct01 = [seed[f"to_oct01_seed{k}"] for k in (42, 1, 2, 3)]
mean04, mean01 = sum(oct_seeds) / 4, sum(oct01) / 4
derived.update({"oct04_seed_mean": round(mean04, 2), "oct01_seed_mean": round(mean01, 2)})
(ROOT / "results" / "readme_derived.json").write_text(json.dumps(derived, indent=1))

md = f"""# Dubai home prices — from a notebook model to a running ML system

**Try it live:** _Hugging Face Space link goes here_ · the demo serves a frozen copy of the model and of its market
history (as of {r['history_as_of']}); the system in this repo refreshes that history daily.

**What it does:** you describe a home in Dubai (area, size, bedrooms, off-plan or ready) and get a price
estimate with an 80% range. Behind it is a LightGBM model trained on {v2['trained_on']['rows']:,} official
Dubai Land Department sales, wrapped in the pieces a real ML product needs: a training pipeline, experiment
tracking, a release gate, an API, a web app, monitoring and automatic retraining, all in Docker.

```text
POST /predict  {{"area": "{q['area']}", "property_type": "{q['property_type']}", "reg_type": "{q['reg_type']}", "area_sqm": {q['area_sqm']}, "rooms": {q['rooms']}}}
-> price AED {r['price_aed']:,.0f}   80% range AED {r['interval_80'][0]:,.0f} – {r['interval_80'][1]:,.0f}   (model {r['model_version']}, market history as of {r['history_as_of']})
```

![app](docs/screenshots/ui_price.png)

## In 30 seconds

* **Accuracy:** replayed over {pol['monthly']['n']:,} real sales in 2025-26, the deployed policy has a median error
  of **{f2(pol['monthly']['mdape_pct'])}%** (about AED {aed['monthly']:,.0f} on a typical sale of
  AED {S['median_price_aed']:,.0f}). The hand-made *building rule* it replaces beat it in none of the
  {n_months} months.
* **What I learned by measuring, not guessing** (details below):
  1. A model left alone decays fast: trained once and never updated, its median error over 2025-26 was
     {f2(pol['frozen_no_refresh']['mdape_pct'])}%. Both fixes help, and they add up: monthly retraining
     alone gives {f2(pol['monthly_no_refresh']['mdape_pct'])}%, a daily refresh of the market history alone gives
     {f2(pol['frozen']['mdape_pct'])}%, and doing both gives {f2(pol['monthly']['mdape_pct'])}%.
  2. My error-based alarm fired only once, and late, so retraining runs on a schedule.
  3. A newer model is not automatically better, but a small loss can be pure training noise. The release gate
     accounts for both.
* **MLOps shown:** pipeline + MLflow registry, champion/challenger gate with a bootstrap interval, FastAPI
  serving with hot-swap, monitoring (error, interval coverage, drift), restart-safe scheduler, {n_tests} tests,
  GitHub Actions CI that trains in a container and calls the API.

## The findings

![replay](docs/replay.png)

I replayed {n_months} months (2025-01 to 2026-10): each month's sales were fed in as if they had just
been registered. Same model settings in every policy.

| Policy | Models trained | Median error | Within ±10% | Median error in AED |
|---|---|---|---|---|
| Trained once, market history never refreshed | 1 | {f2(pol['frozen_no_refresh']['mdape_pct'])}% | {pol['frozen_no_refresh']['within_10pct']:.1f}% | {aed['frozen_no_refresh']:,.0f} |
| Trained once, history refreshed daily | 1 | {f2(pol['frozen']['mdape_pct'])}% | {pol['frozen']['within_10pct']:.1f}% | {aed['frozen']:,.0f} |
| Retrain when the monitor asks | {S['n_models_trained']['triggered']} | {f2(pol['triggered']['mdape_pct'])}% | {pol['triggered']['within_10pct']:.1f}% | {aed['triggered']:,.0f} |
| Retrain monthly, history frozen between retrains | {S['n_models_trained']['monthly_no_refresh']} | {f2(pol['monthly_no_refresh']['mdape_pct'])}% | {pol['monthly_no_refresh']['within_10pct']:.1f}% | {aed['monthly_no_refresh']:,.0f} |
| **Retrain monthly + daily history refresh (deployed)** | {S['n_models_trained']['monthly']} | **{f2(pol['monthly']['mdape_pct'])}%** | {pol['monthly']['within_10pct']:.1f}% | {aed['monthly']:,.0f} |

Differences with {conf_pct}% intervals (months resampled, because errors within a month move together):
daily refresh vs none {D['frozen_minus_frozen_no_refresh']['point']:+.2f} pts ({ci('frozen_minus_frozen_no_refresh')});
monthly retraining vs none {D['monthly_minus_frozen']['point']:+.2f} pts ({ci('monthly_minus_frozen')}).

**1. Stale market history is the silent killer, and retraining alone does not fix it.** The model reads averages such as "price per m² in this area
over the past year" and "the whole market over the past 30 days". If those tables are frozen when the model is
trained, every month of price growth becomes error. An early version of this project served frozen tables
while evaluating with fresh ones, which hid the problem. Now a daily `refresh-features` job rebuilds the tables
without retraining, and the replay measures both versions.

**2. Retrain on a schedule; don't wait for the alarm.** The trained-once model became worse than the building
rule from {first_frozen_worse} on ({S['months_frozen_worse_than_rule']} of {n_months} months). My retrain trigger
(error more than {P['monitoring']['mdape_trigger_pct_points']:.0f} point above the error measured at training)
fired once, after {dec['after_month']}, when the error had already reached {f2(trigger_rec['frozen'])}%.
The threshold was set before the replay and not tuned on it. Training takes under a minute, so the scheduler
retrains every {P['schedule']['retrain_every_days']} days and the gate decides what goes live.

**3. Newer is not always better, and small losses can be noise.** In the real run, v2 (one month newer) had a
median error {f2(v2_dec['diff_pct_points'])} pts higher than v1 on the same {v2_dec['n_sales']:,} unseen sales,
{conf_pct}% interval {f2(v2_dec['ci95'][0])} to {f2(v2_dec['ci95'][1])}. Retraining the *same* data with only a different
random seed moves the error between {f2(min(oct_seeds))}% and {f2(max(oct_seeds))}% on that window
(`results/seed_check.json`). So the gate only rejects a challenger whose whole interval is more than
{f2(P['promotion']['training_noise_margin_pct_points'])} pts worse (a margin measured on an independent 2024
window). v2 was within the noise and went live, but only just: its interval started at {f2(v2_dec['ci95'][0])}.
Averaged over the four seeds, the two training windows score the same ({f2(mean04)}% vs {f2(mean01)}%), so
"within noise" is the right verdict; the single-seed gate reached it narrowly. On that window the seed-to-seed
spread was larger than in June 2024, so the margin is optimistic. The next step is to average several seeds per
model, which shrinks this noise instead of guessing its size.

**Drift:** measured with PSI on *relative* prices (area vs market) and the mix of homes. On raw price levels it
alerted every single month just because the whole market rose. On relative prices it alerted in
{S['months_with_psi_alert']} of {n_months} months, mostly because some areas moved faster than the market. It is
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
"""
(ROOT / "README.md").write_text(md, encoding="utf-8")
print("README.md written")
