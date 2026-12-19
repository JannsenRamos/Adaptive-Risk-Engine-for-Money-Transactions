# UI Upgrade Plan: Streamlit → locally hosted web app

Status: Phases 0–7 done in SAVE (2026-12-19; Cost-Sensitive `app.py` pending), Phase 8 (portfolio) next · Written 2026-12-18 · Frontend: React (decided 2026-12-19)

## Goal

Replace the two Streamlit apps with one web app you run on your own machine at
`http://127.0.0.1:8000` with a single command:

- `Adaptive-Risk-Engine-for-Money-Transactions/app.py` (SAVE: personas, attack toggles, benchmark)
- `Cost-Sensitive-Fraud-Detection/app.py` (cost sliders, threshold sweep)

The app is a FastAPI backend (in `api/`) plus a React frontend (in `dashboard/`).
The frontend uses the same HTTP API that a bank's systems would call, so the demo
also shows the integration story: "here is the endpoint, here is the decision it
returns, here is why".

### Why leave Streamlit

- Streamlit reruns the whole script on every interaction. With cost sliders
  over 100k+ test rows, every change recomputes everything.
- A decision engine needs an API anyway (`api/` is an empty placeholder today).
  Building the UI on that API means you build the integration once.
- Things that are hard in Streamlit: a replayed transaction stream, state kept
  in the URL so you can share a link to "this policy, these costs", custom
  layouts, and keyboard-driven controls.

## Prerequisite: the engine comes first

Don't start the UI until Layers 1 and 2 of the rebuild exist as plain Python
functions with no Streamlit imports. Otherwise the UI gets built on the old
5-signal engine and has to be redone.

- `scoring/`: features built from real PaySim fields, the trained and calibrated model, SHAP reasons
  (the old session/preamble signals moved to `scenario/`)
- `policy/` (new): the three-action cost policy, extended from
  `Cost-Sensitive-Fraud-Detection/src/cost_model.py`
- `artifacts/`: files written by one training run (`python -m scoring.build_artifacts`):
  probabilities for the test period, metrics, PR and calibration curve points,
  model version and date

### Phase 0 outcome (2026-12-19)

- **Dataset switched to the ULB credit-card data** (`data/creditcard.csv`, 48 hours,
  492 frauds, amounts in euros). PaySim was nearly separable (PR-AUC 0.9998 even
  without its artifact features), so every policy tied with a fixed threshold.
  PaySim stays runnable as a comparison: `python -m scoring.build_artifacts --dataset paysim`.
- Split: train hours 0–26, calibration 26–36, test 36–48 (115 frauds), Platt calibration.
- Held-out results: LightGBM PR-AUC 0.79 (95% CI 0.72–0.86) vs logistic regression 0.59.
  Cost policy €3,711 vs best fixed threshold €5,553 vs best fixed two-threshold rule €4,615.
  The saving over the fixed rules is consistent but its 95% interval still includes zero,
  so the UI must show the intervals, not only the point estimates.
- Artifacts live in `artifacts/<dataset>/`; the API reads `artifacts/creditcard/` by default.

### Phase 1 outcome (2026-12-19)

`python -m api` serves on 127.0.0.1:8000 (docs at `/docs`). Endpoints as built:

| Endpoint | Measured |
|---|---|
| `GET /api/health`, `GET /api/meta`, `GET /api/results` | ≤ 5 ms |
| `POST /api/policy/evaluate` (all policies, fixed rules re-tuned on cal) | 49 ms; 194 ms with `bootstrap: true` |
| `GET /api/policy/points` (all test frauds + 3,000 genuine) | 30 ms |
| `POST /api/score` (`row_id` or raw `transaction`) | 28 ms |
| `GET /api/transactions` (filter by fraud/decision, sort by time/risk) | – |
| `POST /api/replay` (time order + running totals) | 22 ms per 200 rows |

`POST /api/scenario/run` was added in Phase 5 (below). Tests in `tests/test_api.py` check the
API reproduces the build's numbers exactly.

### Phase 2 outcome (2026-12-19)

- `dashboard/`: Vite + React 19 + TypeScript 5.9. `npm run gen:api` regenerates
  `src/api/schema.d.ts` from `api/schemas.py`; `npm run build` writes `dist/`, which
  `python -m api` serves at http://127.0.0.1:8000.
- Dev loop: `python -m api --reload` and, in `dashboard/`, `npm run dev`
  (http://127.0.0.1:5173, `/api` forwarded to :8000).
- Results page: cost per policy with bootstrap intervals (LightGBM or logistic
  regression), PR curves, calibration by risk group, SHAP importance, time split,
  sensitivity table, data notes. Every chart has a table view; light and dark modes
  use the validated reference palette.
- `/api/results` is now fully typed, so the page has no untyped data.

### Phase 3 outcome (2026-12-19)

- Policy page at `/policy`: six cost sliders (liability, step-up friction and catch
  rate, investigation cost, churn chance, CLV), a model toggle, and the derived cost of
  one wrong block. Settings live in the page address, so a link reopens them.
- Decision map: amount × P(fraud), both on log scales, shaded approve / step-up / block,
  with every test fraud and a 3.2% sample of genuine rows. The boundaries are computed
  in the browser (`dashboard/src/policy.ts`, a copy of the closed form in
  `policy/costs.py`), so they follow a slider while it is dragged. The best fixed rule
  is shown as dashed lines. Hover reads a transaction or the thresholds at an amount;
  arrow keys do the same; the table view lists the thresholds at set amounts.
- Totals come from `/api/policy/evaluate` 150 ms after a slider stops (measured: the
  tiles update about 290 ms after the change). A second request adds the 95% bootstrap
  intervals, so the headline numbers don't wait for it.
- Checks: `src/policy.test.ts` compares the TypeScript rule with Python on 5 cost settings
  × 302 rows (fixture from `dashboard/scripts/policy_fixture.py`);
  `test_policy_page_totals_match_python` checks the page's totals against `policy/`
  called directly, for both models and three settings.

### Phase 4 outcome (2026-12-19)

- Cost settings now live in a shared hook (`dashboard/src/useCosts.ts`) and carry between
  Policy, Decide and Replay through the page address; the nav links keep them.
- Decide (`/decide`): browse test transactions (all / fraud / genuine, by risk or time,
  12 per page) or pick a random fraud or genuine one; opens on the first fraud the default
  costs send to step-up. Shows P(fraud), the decision, the true label, a strip placing
  the score against this amount's thresholds, the expected cost of each action (table view
  writes out each formula with its numbers) and the top five SHAP reasons as diverging bars.
- Replay (`/replay`): the 12-hour test period loads in 5,000-row chunks (about 3 s) and
  plays on a clock at 1 min/s, 10 min/s or 1 h/s, with a scrubber and skip to end. Running
  totals for the cost policy and the best fixed rule (approve everything on request), a
  cost-so-far chart and a feed of the latest step-ups, blocks and frauds; each feed row
  opens in Decide.
- At the end of a replay every total equals `/api/policy/evaluate` for the same costs
  (checked in the browser at €8 friction: €4,927 vs €5,555, 86 stepped up, 52 blocked).
- Checks: `test_decide_page_matches_python` scores 12 real rows under three cost settings
  and compares score, decision and label with Python; `policy.test.ts` now also checks
  per-row costs and fixed-rule decisions against `row_costs` and `fixed_actions`.
- Fixed on the way: the test period's `last_step` is a whole hour (47), so the replay
  runs to `last_step + 1`; an earlier version stopped at 47:00 and missed 4,856 rows.

### Phase 5 outcome (2026-12-19)

- `scenario/simulate.py`: simulates one persona's genuine payments (from
  `data/personas.json`) plus 50 of each chosen attack (session hijack, card-not-present,
  credential stuffing, account drain). Base scores are drawn from the real model's scores
  on genuine test rows, because these attacks use the customer's own account; a slider
  hands a share of attacks scores from real fraud rows instead. `scenario/context.py`
  supplies the preamble, purpose-drift and amount signals, plus a burst flag; they shift
  the score in log-odds by assumed weights, centred on the persona's genuine behaviour.
  The cost policy then decides without and with the shift.
- Money is in pesos with scenario-only cost settings (`CostParams()` defaults), never
  mixed with the euro settings used on the real data.
- `GET /api/scenario/options`, `POST /api/scenario/run` (about 0.2 s); every response
  carries `synthetic: true` and the banner text.
- Scenario page (`/scenario`, marked "simulated" in the nav, no cost settings carried
  in): a sticky banner with no close button, persona and attack controls, signal
  strength (0–3×), share of attacks visible to the base model, a new-draw button; then
  without → with tiles, stopped share per attack, signal means, a sample of simulated
  transactions and the assumptions.
- Example (Functional Professional, all attacks, 1×): attack money stopped 1% → 57%,
  genuine customers interrupted 10 → 18 of 2,000. At 2.5×: 87%, but 78 interrupted.
  Small attacks (card-not-present, credential stuffing) mostly stay approved, because a
  step-up costs more than they would lose.
- `tests/test_scenario.py`: responses are marked synthetic and repeatable for a seed;
  running every persona leaves `/api/results` and `/api/policy/evaluate` byte-for-byte
  unchanged; no module behind a reported number imports `scenario`; the Results, Policy,
  Decide and Replay pages never call the scenario API.
- Also fixed: `app.py` now opens `personas.json` and `weights_config.json` as UTF-8, so the
  old Streamlit app shows `₱` instead of `â‚±` on Windows.

### Phase 6 outcome (2026-12-19)

- `run.ps1` (plain ASCII, works in Windows PowerShell 5.1 and PowerShell 7): picks a
  Python that has the packages (`-Python`, else `.venv`, `venv`, then `python` on PATH;
  checked with `find_spec`, so no slow imports); builds `artifacts/creditcard/` if the
  manifest is missing (or says where to download `creditcard.csv`); runs `npm ci` if
  `node_modules` is missing; rebuilds `dashboard/dist` if it is missing or older than any
  source file; then starts `python -m api`. Options: `-Port`, `-Open`, `-Rebuild`.
  Honours `SAVE_DATASET`, `SAVE_ARTIFACTS_DIR` and `CREDITCARD_CSV`.
- Checked on a fresh clone of the branch in a new venv: `pip install -r requirements.txt`
  then `./run.ps1` trained the models (141 s), ran `npm ci`, built the dashboard and
  served every page; the rebuilt totals matched the committed run (€3,711 cost policy,
  €4,615 two thresholds). A second run goes straight to serving (about 13 s, mostly the
  API loading). Missing packages and a missing dataset each stop with a one-line fix.
- README: a "Run the decision engine locally" section at the top (pages, prerequisites,
  `run.ps1`, the manual commands for macOS/Linux, dev commands); the old Streamlit text
  below it is marked as the old simulator with synthetic benchmark numbers.
- Fixed on the way: three PaySim split tests in `tests/test_scenario_signals.py` failed
  on a fresh clone (the PaySim CSV is not in Git); they now skip when it is missing.

### Phase 7 outcome (2026-12-19)

- Deleted `app.py` (the Streamlit simulator) and dropped `streamlit` and `plotly` from
  `requirements.txt` and `.streamlit/` from `.gitignore`. Nothing else imported them:
  `git grep -i "streamlit|plotly"` now finds only this plan.
- README rewritten for the decision engine: what it does, how to run it, the three
  layers, the held-out results (PR-AUC 0.79 vs 0.59 baseline; €3,711 cost policy vs
  €4,615 two thresholds vs €16,413 approve everything), project layout and data. The old
  five-signal claims and the synthetic benchmark are gone.
- Kept `logic/` and `simulation/` (the earlier engine): `tests/test_scenario_signals.py`
  still tests `logic/velocity.py`; they are marked "kept for reference" in the README.
- Cost-Sensitive-Fraud-Detection: its `app.py` and `.streamlit/` were never committed,
  so deleting them is not reversible; left for the owner to decide.

## Architecture

```
dashboard/  React + Vite + TypeScript ──fetch /api/*──▶  api/  FastAPI
   └─ built to dashboard/dist ◀──served as static files── (same process)
                                                         │
                                  scoring/, policy/, artifacts/ (loaded once)
```

- **One process, one port.** FastAPI serves `/api/*` and the built frontend.
  It listens on `127.0.0.1` only, with no login, because it runs only on your machine.
- **Dev mode.** Vite on `:5173` passes `/api` through to Uvicorn on `:8000`, so
  both reload on save.
- **The model loads once** at startup (FastAPI `lifespan`). Test-period scores
  are precomputed into `artifacts/`, so the policy sliders only redo numpy math,
  not model inference.
- **Typed client.** Generate TypeScript types from FastAPI's OpenAPI schema
  (`openapi-typescript`), so the backend and frontend can't drift apart.
- **Frontend libraries:** TanStack Query for fetching and caching, React Router
  for pages, plain CSS variables for the theme. Charts are small hand-written SVG
  components in `dashboard/src/charts/` (changed from ECharts in Phase 2: exact
  mark specs, hover tooltips and a table view per chart, no extra dependency).

### API endpoints

| Method & path | Input | Returns |
|---|---|---|
| `POST /api/score` | one transaction | calibrated p(fraud), cost of each action, chosen action, top 5 SHAP reasons |
| `POST /api/policy/evaluate` | cost settings | approve/step-up/block counts, fraud stopped, friction cost, comparison with fixed thresholds, boundary points to plot |
| `GET /api/results` | – | held-out metrics vs baseline, PR curve, calibration points, fraud rate per period, model version |
| `GET /api/replay?from_step=&limit=` | page | test-period transactions in step order with decisions |
| `POST /api/scenario/run` | persona and attack toggles | simulated results, always marked `"synthetic": true` |
| `GET /api/health` | – | model version, when artifacts were built |

The cost settings are the friction fee, the share of fraud step-up catches,
the investigation cost, the churn probability, CLV, and the liability regime
(compliant ×0.5 or non-compliant ×1.0).

## Pages

Each page replaces part of an existing app.

1. **Decide** (replaces SAVE's Live tab). Enter a transaction or pick a real one
   from the test period. Shows p(fraud), three bars with the expected cost of
   each action, the chosen action, and the top SHAP reasons (most credit-card
   features are anonymised, V1–V28, so reasons name them as such). Pick-a-real-row
   is the main input, since a hand-typed transaction can't supply V1–V28.
2. **Policy** (replaces the Cost-Sensitive dashboard). The cost sliders, plus the
   main chart: amount on the x-axis, p(fraud) on the y-axis, shaded into approve,
   step-up and block regions that move as the sliders move. Below it: fraud
   stopped, customers stepped up or blocked, and the same figures for the best
   fixed threshold.
3. **Results** (replaces the Benchmark tab). Metrics on the later held-out
   period compared with the baseline, PR curve, calibration plot, and a table of
   fraud rate per period (it rises from 0.08% to 1.5% across PaySim, so readers
   need it to read precision correctly). Read-only, with the model version and date.
4. **Replay** (replaces the session log). Plays test-period transactions in
   order with running totals. This is the "watch it work" view for demos and
   screen recordings.
5. **Scenario** (replaces the attack sidebar). Personas and attack toggles run
   on top of the policy. A banner that can't be dismissed says *Simulated data:
   not included in any reported metric*. Session and device rules are marked
   *needs real device data in production*.

Removed: the hand-written waterfall in the Explainer tab (SHAP replaces it) and
the "5 signals" framing.

### Design notes

- A dense analyst-tool layout, not a marketing page: a left nav, one main chart
  per page, numbers in tabular figures.
- Money shown in the dataset's own currency, read from `manifest.json` (`€` for the
  credit-card data). Never relabel euros as pesos.
- Action colors that are safe for color-blind readers, plus labels, so meaning
  never depends on color alone (don't use red/green).
- Slider changes update the charts within about 300 ms: wait 150 ms after the
  slider stops, then make one request.
- Page state (page, sliders) lives in the URL, so a link reproduces the view.

## Phases

| # | Work | Done when |
|---|---|---|
| 0 | Engine prerequisite: `scoring/`, `policy/`, `artifacts/` | `pytest` passes; one script rebuilds `artifacts/` |
| 1 | API: endpoints, Pydantic schemas, startup loading | `/docs` lists every endpoint; `TestClient` tests pass; `/api/policy/evaluate` responds in under 150 ms on the full test period |
| 2 | Frontend shell: Vite app, routing, layout, theme, generated types; Results page first, since it's read-only | Results page matches the numbers in `artifacts/` |
| 3 | Policy page | Sliders move the boundaries; totals match `policy/` run directly from Python |
| 4 | Decide and Replay pages | Scoring a real test row returns the same decision as the Python call |
| 5 | Scenario page | Synthetic results never appear on the Results or Policy pages (add a test for this) |
| 6 | Packaging: `run.ps1` (build the frontend if needed, then start Uvicorn); README section | A fresh clone runs with `pip install -r requirements.txt`, `npm ci`, `./run.ps1` |
| 7 | Remove Streamlit: delete both `app.py` files, `.streamlit/`, and the streamlit/plotly dependencies once every page works | `grep -r streamlit` finds nothing |
| 8 | Portfolio: screenshots and a Replay GIF; rewrite `src/content/projects/save-engine.md` | No mention of "1,000-transaction benchmark", "5 signals" or "adaptive personas" as real results |

Phases 2 to 5 can be reordered, but Results goes first because it has no inputs
and checks the whole chain from `artifacts/` to the API to the chart.

## Folder layout after the upgrade

```
api/
  main.py          FastAPI app, lifespan, static mount
  routers/         score.py, policy.py, results.py, replay.py, scenario.py
  schemas.py       Pydantic models (source of the TypeScript types)
dashboard/
  package.json, vite.config.ts
  src/pages/       Decide, Policy, Results, Replay, Scenario
  src/api/         generated types and fetch hooks
  dist/            build output (gitignored)
policy/            three-action cost policy
artifacts/         generated by training (gitignored, rebuilt by script)
tests/api/         endpoint tests
run.ps1
```

## Risks and open decisions

- **Node is required.** v24 is installed here. If you want to avoid a build step,
  the fallback is FastAPI with Jinja templates, htmx and ECharts from a CDN. It's
  simpler, but the Policy page's live boundary chart would be harder to build.
  Recommendation: React.
- **Python 3.14 and pyarrow.** `make_splits.py` already falls back to gzip CSV;
  `artifacts/` should use `.npz` and JSON so it never needs pyarrow.
- **Size of the test period.** If the split is at step 600, the test period is
  about 104k rows and numpy recomputation is easy. A larger test period may need
  precomputed slider grids.
- **Two repos.** The Cost-Sensitive dashboard gets folded into SAVE. Leave a
  README pointer in `Cost-Sensitive-Fraud-Detection` once its cost code is ported.
