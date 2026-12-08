# Wind Turbine Predictive Maintenance & Failure Intelligence System

Detecting wind turbine failures **before they happen** using classical machine
learning on real industrial SCADA sensor data — with rigorous, leakage-safe
validation on turbines the models have never seen.

> **Headline result:** trained on 4 turbines and tested on the 5th, rotating
> through all five, LightGBM reaches a mean PR-AUC of 0.099 against a no-skill
> rate of 0.017. That is a weak but real signal, useful for deciding which
> turbines to inspect first, not for raising alarms. It is uneven: on one of the
> five turbines (asset 10) every model scored below that turbine's no-skill rate.

---

## The problem

Unplanned wind turbine failures are expensive: emergency crews, crane rentals, and
days of lost generation. Fixed-schedule maintenance wastes money servicing healthy
turbines. The goal is **condition-based maintenance** — predict which turbines are
degrading, early enough to act.

**ML framing:** given 10-minute SCADA sensor readings, predict whether a turbine is
inside the run-up window to a real fault — using only information available at
prediction time, and generalising to turbines not seen during training.

---

## Dataset

**[CARE to Compare](https://zenodo.org/records/15846963)** (Fraunhofer IEE), derived
from the **EDP open wind-farm data** — 5 onshore turbines in Portugal.

| Property | Value |
|---|---|
| Turbines | 5 (assets 0, 10, 11, 13, 21) |
| Datasets | 22 (12 fault runs, 10 normal runs) |
| Rows | ~1.2 million (10-min sampling) |
| Sensors | 83 raw SCADA channels |
| Real faults | 12 events: 6 hydraulic, 3 gearbox, 2 generator-bearing, 1 transformer |

![Fault event structure](reports/figures/02_event_structure.png)

*The 12 fault events across 5 turbines: hydraulic dominates, transformer has a single
example — which is why the target stays binary.*

The core difficulty — and what makes this realistic — is that **12 fault events is
very few**. This scarcity drives every design decision below.

---

## Key results

### 1. A real, subtle, fault-specific signal exists

EDA showed sensor signatures before faults are real but **not** simple thresholds —
they are fault-specific (a hot generator bearing predicts a bearing failure, not a
hydraulic one) and buried in noise. This ruled out naive rules and motivated
engineered temporal features.

![Pre-fault sensor drift](reports/figures/02_prefault_genbearing.png)

*Generator-bearing temperatures reaching sustained highs approaching the labeled
fault window (red), while ambient stays flat — the signal is real but noisy.*

### 2. Honest validation: leave-turbines-out

With 5 turbines and 12 events, a random train/test split leaks massively (adjacent
10-minute rows are near-identical). Every model here is validated with
**GroupKFold on turbine ID** — trained on 4 turbines, tested on the 5th it has never
seen. This is the real deployment scenario, and it is far harder than a random split.

### 3. Supervised classification — strongest for mechanical faults

Model progression on leave-turbines-out folds (metric: PR-AUC, baseline 0.017):

| Model | Mean PR-AUC | vs baseline |
|---|---|---|
| Logistic Regression | 0.035 | 2× |
| Random Forest | 0.081 | 5× |
| XGBoost | 0.088 | 5× |
| **LightGBM** | **0.099** | **6×** |

The mean hides a lot of spread between turbines. LightGBM's PR-AUC per held-out
turbine, against that turbine's own positive rate:

| Test turbine | Positive rate | LightGBM PR-AUC |
|---|---|---|
| 21 | 0.019 | 0.287 |
| 11 | 0.010 | 0.074 |
| 0 | 0.016 | 0.069 |
| 13 | 0.011 | 0.045 |
| 10 | 0.025 | 0.020 |

Turbine 21 carries most of the average. On turbine 10 the model does worse than
chance, and so do logistic regression, Random Forest and XGBoost. Scored on all
turbines pooled together instead of averaged per fold, LightGBM's PR-AUC is 0.064.

By fault type, gearbox bearings (21x over the no-skill rate) and gearbox
failures (13x) score best, then the transformer fault (11x). Hydraulic faults
reach 4.7x, and the two generator-bearing faults show no signal (0.8x) because
they behave in opposite ways. These lifts are measured against
normal-operation rows only, and the transformer and gearbox-bearing types have
one event each, so treat them as hints, not results.

### 4. Anomaly detection, and why event counts are not the result

Isolation Forest and Local Outlier Factor were trained on normal operation only
and evaluated the same leave-one-turbine-out way.

The notebooks count a fault as "detected" when a method's average score inside
the fault window (24 hours before the event starts, through to its end) is
higher than outside it, by any amount. By that rule LightGBM detects 9 of 12
faults, Isolation Forest 6, LOF 2, and at least one of the three catches all
12. That rule is too weak to mean much. I scored three random signals the same
way, and together they "caught" between 9 and 12 of the 12 faults, about 10 on
average. Every Isolation Forest ratio is between 0.97 and 1.06, which is
noise. The window also includes the event period itself, so this is not a
measure of how early a fault is flagged.

What does stand out is the size of the separation for some faults. LightGBM's
score is at least 5x higher inside the window than outside for five faults (one
of the two gearbox faults, the gearbox-bearing fault, the transformer fault and
two hydraulic faults). For generator-bearing fault 40, where LightGBM's ratio is
0.02, LOF gives the clearest signal (1.86x). That suggests different fault types
may need different detectors, but with 12 events it is a lead to follow up, not
a finding.

### 5. Explainability

SHAP was run on the final LightGBM model, which was trained on all five turbines.
Its top features are 24-hour rolling temperatures of the components that fail,
and engineered features rank above raw sensors.

For the transformer failure, the top risk driver is the transformer's own
temperature. That is a sensible thing to have learned, but it is not proof that
the model can locate a new transformer fault: this is the only transformer
fault in the data, and it was part of the final model's training set. The other
11 faults were not traced to a component individually.

![SHAP summary](reports/figures/08_shap_summary.png)

*SHAP feature importance: 24-hour rolling temperatures of the components that fail
dominate, and engineered features rank above raw sensors.*

### 6. Deliverable — a fused risk score

The three signals are fused (heuristic, documented weights) into one risk score,
banded Low → Critical. Validated: pre-fault rate rises monotonically across bands
(**1.2% → 18.4%**, an ~11× concentration in the Critical band). Output is a
per-turbine maintenance priority ranking.

---

## Pipeline

```
Raw SCADA + fault logbook
        │
   01  Data understanding   (found: status_type_id is NOT the label — it leaks)
   02  EDA                  (signal exists, subtle, fault-specific)
   03  Cleaning             (leakage-safe; pitch-angle wrap fix; Avg signals only)
   04  Feature engineering  (lag / rolling / rate-of-change / domain deltas; 184 features)
   05  Target + validation  (binary target from event windows; leave-turbines-out folds)
        │
   06  Classification       (LogReg → RF → XGBoost → LightGBM)
   07  Anomaly detection    (Isolation Forest + LOF)
   08  SHAP explainability  (per-component attribution)
   09  Risk scoring         (fused score → maintenance priority ranking)
```

---

## What makes this rigorous

- **Caught a target-leakage trap.** `status_type_id` looked like a fault label but is
  an operating-state code present in healthy turbines too — using it would have
  produced fake results. Verified against the raw event windows instead.
- **Leakage-safe features.** Every temporal feature is backward-looking only, verified
  with inline sanity checks; computed per-file so windows never cross run boundaries.
- **Honest metrics.** PR-AUC and recall (not accuracy) at ~1.6% positives; results
  reported per-fold and per-fault-type, never hidden behind a single average.
- **Documented limitations** (see below) rather than overclaimed performance.

---

## Honest limitations

- **12 fault events** is a small sample; single-event fault types (transformer,
  gearbox-bearings) are suggestive, not statistically robust.
- **Not a hard alarm.** Row-level precision is low; the system is decision-support for
  *prioritisation* (which turbines to inspect first), not automated alarming.
- **No healthy-turbine baseline** — every turbine in the benchmark eventually faulted,
  so the ranking reflects *degree* of risk among at-risk turbines.
- **No separate final holdout** — with only 5 turbines, leave-turbines-out
  cross-validation is used throughout rather than sacrificing turbines to a held-out
  set. Correlation-based feature pruning saw all folds (a minor, noted leak; pruning
  removed redundancy only, not target-based selection).

---

## Tech stack

`pandas` · `numpy` · `scikit-learn` · `xgboost` · `lightgbm` · `shap` ·
`matplotlib` · `seaborn`

Classical ML only — no deep learning (deliberate: 12 events would overfit a deep
model), no deployment layer. The focus is disciplined applied ML: leakage-safe
temporal validation, honest evaluation under extreme class imbalance, and translating
model output into maintenance decisions.

---

## Reproducing

```bash
# Python 3.11 (SHAP compatibility)
conda create -n windturbine python=3.11 -y
conda activate windturbine
pip install -r requirements.txt
```

1. Download the [CARE to Compare dataset](https://zenodo.org/records/15846963) and
   place **Wind Farm A** in `data/raw/Wind Farm A/`.
2. Run the notebooks in order (`01` → `09`).

Data is not included in this repo (size + CC-BY-SA licensing) — see the download step
above.

---

## Repository structure

```
├── notebooks/        # 01–09, the full analytical pipeline
├── data/             # raw + processed (gitignored)
├── reports/
│   ├── figures/      # EDA plots, SHAP summary
│   └── model_results/# saved model, predictions, risk scores
├── requirements.txt
└── LICENSE           # MIT (code); data under EDP/CARE terms
```