# SAVE: a cost-based fraud decision engine

> Scores each card payment for fraud risk, then picks **approve**, **step-up** or
> **block** by whichever has the lowest expected cost: fraud loss against the cost of
> interrupting a genuine customer.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2C9F45)

---

## Run the decision engine locally

The engine runs as one local web app at **http://127.0.0.1:8000**: a FastAPI backend
(`api/`) that also serves the React dashboard (`dashboard/`). It only listens on your
own machine.

| Page | What it shows |
| :--- | :--- |
| **Results** | Risk model and cost-policy results on the held-out last 12 hours of real transactions |
| **Policy** | Cost sliders that move the approve / step-up / block boundaries, with totals and 95% intervals |
| **Decide** | One real test transaction: its score, the expected cost of each action, and the reasons (SHAP) |
| **Replay** | The test period played back in time, cost policy against a fixed-threshold rule |
| **Scenario** | Simulated attacks on synthetic personas. Clearly labelled, and never part of a reported metric |

### What you need

- **Python 3.10+** and **Node.js 20+** (Node is only used to build the dashboard)
- The ULB credit-card dataset: download `creditcard.csv` from
  [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and put it in `data/`
  (it is not in Git)

### First run (Windows)

```powershell
git clone https://github.com/JannsenRamos/Adaptive-Risk-Engine-for-Money-Transactions.git
cd Adaptive-Risk-Engine-for-Money-Transactions
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
./run.ps1
```

`run.ps1` does whatever is still missing and then starts the server:

1. picks a Python that has the packages (`.venv`, then `venv`, then `python` on PATH);
2. trains the models and writes `artifacts/creditcard/` if they don't exist yet
   (first run only, a few minutes);
3. runs `npm ci` in `dashboard/` if `node_modules` is missing;
4. builds the dashboard if `dashboard/dist` is missing or older than its sources;
5. starts the API. Press **Ctrl+C** to stop.

Later runs skip straight to step 5. Options: `-Port 8080`, `-Open` (opens the browser
when the server is ready), `-Rebuild` (forces a dashboard build), `-Python <path>`.

If PowerShell refuses to run scripts, use
`powershell -ExecutionPolicy Bypass -File .\run.ps1`, or allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### macOS / Linux, or by hand

```bash
pip install -r requirements.txt
python -m scoring.build_artifacts          # once: writes artifacts/creditcard/
(cd dashboard && npm ci && npm run build)  # once, and after frontend changes
python -m api                              # http://127.0.0.1:8000, API docs at /docs
```

### Developing

```bash
python -m api --reload            # API, restarts on Python changes
cd dashboard && npm run dev       # dashboard with hot reload at http://127.0.0.1:5173
pytest                            # engine and API tests
cd dashboard && npm test          # frontend tests
cd dashboard && npm run gen:api   # regenerate TypeScript types after changing api/schemas.py
```

---

## How it works

**1. Risk model, on real transactions.** The ULB credit-card dataset (284,807 card
payments over two days in September 2013, 492 frauds) is split by time, never at
random: hours 0–26 train the models, hours 26–36 calibrate them and tune the comparison
rules, and hours 36–48 are held out for every reported number. LightGBM is compared
with a logistic-regression baseline; scores are calibrated (Platt) so they can be used
as probabilities, and SHAP gives the reasons for each score.

**2. Cost policy, per transaction.** For P(fraud) = p and amount = a:

```
approve  = p · L · a
step-up  = (1 − p) · F  +  p · (1 − c) · L · a
block    = (1 − p) · B          where B = investigation + churn × customer value
```

`L` is the share of a missed fraud the provider pays, `F` the cost of asking a genuine
customer to verify, `c` the share of fraud that step-up stops. The cheapest action wins,
so a €2 payment and a €2,000 payment with the same score can get different decisions.
Every cost is an assumption you can change on the Policy page.

**3. Scenario mode, synthetic.** Attacks such as session hijack and account drain use
the customer's own account and leave no trace in card data, so they can't be measured
here. The Scenario page simulates them on hand-made personas to show how session
signals could help. It is labelled as simulated everywhere, and tests check that it
never feeds the Results, Policy, Decide or Replay pages.

## Results (held-out test period, 92,575 payments, 115 frauds)

| Model | PR-AUC (95% CI) |
| :--- | :---: |
| LightGBM, calibrated | 0.79 (0.72–0.86) |
| Logistic regression baseline | 0.59 (0.50–0.68) |
| Fraud rate (what a random score gets) | 0.0012 |

Total cost with the default assumptions (liability 100%, step-up €1, catch rate 85%,
wrong block €20):

| Policy | Total cost | Fraud € stopped | Genuine customers interrupted |
| :--- | ---: | ---: | ---: |
| **Cost policy** (per-transaction thresholds) | **€3,711** | 81% | 540 |
| Two fixed thresholds (step-up and block) | €4,615 | 74% | 219 |
| One fixed block threshold | €5,553 | 68% | 11 |
| Approve everything | €16,413 | 0% | 0 |

Fixed thresholds were tuned on the calibration period, not on the test period. The cost
policy interrupts more genuine customers, because with a €1 step-up that is cheap; raise
the step-up cost on the Policy page and it interrupts fewer. Rebuild everything with
`python -m scoring.build_artifacts`.

## Project layout

```
api/          FastAPI app: /api endpoints, Pydantic schemas, serves the dashboard
dashboard/    React + TypeScript (Vite) dashboard; types generated from the API
scoring/      datasets, features, time split, models, calibration, SHAP, build_artifacts
policy/       costs.py: expected costs, decisions, fixed-rule baselines, bootstrap
scenario/     synthetic personas and attacks for the Scenario page only
artifacts/    built models and results (not in Git; made by build_artifacts)
data/         datasets (not in Git), personas.json, PaySim loader
logic/, simulation/   the earlier five-signal engine, kept for reference
tests/        pytest: engine, API, and the scenario fence
run.ps1       one-command start on Windows
```

## Data

| Source | Use |
| :--- | :--- |
| [ULB credit-card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | All reported results. Amounts in euros; features V1–V28 are anonymised (PCA) |
| [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) | Optional comparison run (`--dataset paysim`); it is itself simulated |
| `data/personas.json` | Six hand-made personas, Scenario page only |

## License

MIT
