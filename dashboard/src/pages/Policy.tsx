import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useEvaluate, useMeta, usePoints, type Interval, type Meta, type PolicyEvaluate } from "../api/client";
import { BarChart } from "../charts/BarChart";
import { DecisionMap, X_MIN, type FixedRule, type MapPoint } from "../charts/DecisionMap";
import { PolicyTable, policyRows, significance } from "../components/policy";
import { Card, ErrorBox, Loading, Slider, StatTile, Toggle } from "../components/ui";
import { MODEL_NAMES, int, money, moneyCompact, pct, prob } from "../format";
import { COST_KEYS, blockCost, boundary, costsFromSearch, type Costs } from "../policy";

type Limits = Record<keyof Costs, [number, number]>;
const STEP: Record<keyof Costs, number> = {
  liability: 0.05, stepup_friction: 0.25, stepup_catch_rate: 0.01,
  investigation_cost: 1, churn_prob: 0.01, clv: 10,
};
const TABLE_AMOUNTS = [1, 10, 50, 100, 250, 1000, 5000, 20000];

function useDebounced<T>(value: T, key: string, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, ms]);
  return v;
}

export function PolicyPage() {
  const meta = useMeta();
  if (meta.error) return <ErrorBox error={meta.error} />;
  if (!meta.data) return <Loading what="settings" />;
  return <PolicyView meta={meta.data} />;
}

function PolicyView({ meta }: { meta: Meta }) {
  const cur = meta.currency_symbol;
  const m$ = (v: number) => money(v, cur);
  const m$2 = (v: number) => money(v, cur, 2);

  const defaults = useMemo(() => {
    const d = meta.cost_defaults;
    return Object.fromEntries(COST_KEYS.map((k) => [k, d[k]])) as Costs;
  }, [meta]);
  // Ranges reach well past the defaults, whatever the dataset
  const limits = useMemo<Limits>(() => ({
    liability: [0, 1],
    stepup_friction: [0, Math.max(20, defaults.stepup_friction * 4)],
    stepup_catch_rate: [0, 1],
    investigation_cost: [0, Math.max(100, defaults.investigation_cost * 4)],
    churn_prob: [0, 0.5],
    clv: [0, Math.max(2000, defaults.clv * 4)],
  }), [defaults]);

  const [search, setSearch] = useSearchParams();
  const searchKey = search.toString();
  const costs = useMemo(() => costsFromSearch(search, defaults, limits),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [searchKey, defaults, limits]);
  const models = meta.policy_models;
  const model = models.includes(search.get("model") ?? "") ? search.get("model")! : models[0]!;

  const update = (k: string, v: string | null) => setSearch((prev) => {
    const n = new URLSearchParams(prev);
    if (v === null) n.delete(k); else n.set(k, v);
    return n;
  }, { replace: true });
  const setCost = (k: keyof Costs, v: number) =>
    update(k, Math.abs(v - defaults[k]) < STEP[k] / 2 ? null : String(v));
  const setModel = (m: string) => update("model", m === models[0] ? null : m);
  const reset = () => setSearch(model === models[0] ? {} : { model }, { replace: true });
  const changed = COST_KEYS.some((k) => search.has(k));

  // Boundaries follow the sliders at once; totals wait 150 ms after they stop
  const costsKey = COST_KEYS.map((k) => costs[k]).join(",");
  const settled = useDebounced(costs, costsKey, 150);
  const pending = settled !== costs && COST_KEYS.some((k) => settled[k] !== costs[k]);
  const fast = useEvaluate(model, settled, false);
  const slow = useEvaluate(model, settled, true);
  const pts = usePoints(model);

  const points = useMemo<MapPoint[]>(() => {
    const d = pts.data;
    return d ? d.amount.map((a, i) => ({ amount: a, p: d.p[i]!, fraud: d.is_fraud[i] === 1 })) : [];
  }, [pts.data]);
  const xMax = useMemo(() => Math.max(1000, ...points.map((p) => p.amount)) * 1.15, [points]);

  const ev = fast.data;
  const two = ev?.results.fixed_two_thresholds;
  const fixedRule: FixedRule | null = two?.t_block != null ? { t_block: two.t_block, t_stepup: two.t_stepup } : null;
  const [showFixed, setShowFixed] = useState<"show" | "hide">("show");
  const stale = pending || fast.isPlaceholderData || fast.isFetching;
  const intervals = slow.data && !slow.isPlaceholderData && !pending ? slow.data.intervals : null;

  const B = blockCost(costs);
  const stepupSomewhere = [X_MIN, 1, 10, 100, 1000, 10000, xMax].some((a) => {
    const [lo, hi] = boundary(a, costs);
    return hi > lo;
  });

  if (fast.error) return <ErrorBox error={fast.error} />;

  return (
    <>
      <header className="page-head">
        <h1>Policy</h1>
        <p>
          Set what each outcome costs and see where the policy switches between approve, step-up and block.
          Totals are worked out on the real held-out test period; the fixed rules are re-tuned on the
          calibration period for every setting. All money in {meta.currency}.
        </p>
      </header>

      <div className="policy-layout">
        <aside className="card controls" aria-label="Cost settings">
          <div className="controls-head">
            <h2>Cost settings</h2>
            <button className="btn" onClick={reset} disabled={!changed}>Reset</button>
          </div>
          <div className="control-group">
            <div className="group-label">Score from</div>
            <Toggle label="Model" value={model} onChange={setModel}
                    options={models.map((k) => ({ value: k, label: MODEL_NAMES[k] ?? k }))} />
          </div>

          <div className="control-group">
            <div className="group-label">Missed fraud</div>
            <Slider label="Share of a missed fraud we pay" value={costs.liability} min={0} max={1}
                    step={STEP.liability} format={(v) => pct(v, 0)} defaultValue={defaults.liability}
                    onChange={(v) => setCost("liability", v)}
                    hint="100%: the provider absorbs the whole amount. 50%: the loss is shared." />
          </div>

          <div className="control-group">
            <div className="group-label">Step-up</div>
            <Slider label="Friction per genuine customer" value={costs.stepup_friction} min={limits.stepup_friction[0]}
                    max={limits.stepup_friction[1]} step={STEP.stepup_friction} format={m$2}
                    defaultValue={defaults.stepup_friction} onChange={(v) => setCost("stepup_friction", v)}
                    hint="The OTP, the delay, the payments people give up on." />
            <Slider label="Share of fraud step-up stops" value={costs.stepup_catch_rate} min={0} max={1}
                    step={STEP.stepup_catch_rate} format={(v) => pct(v, 0)} defaultValue={defaults.stepup_catch_rate}
                    onChange={(v) => setCost("stepup_catch_rate", v)} />
          </div>

          <div className="control-group">
            <div className="group-label">Wrongly blocked customer</div>
            <Slider label="Investigation cost" value={costs.investigation_cost} min={limits.investigation_cost[0]}
                    max={limits.investigation_cost[1]} step={STEP.investigation_cost} format={m$}
                    defaultValue={defaults.investigation_cost} onChange={(v) => setCost("investigation_cost", v)} />
            <Slider label="Chance they leave" value={costs.churn_prob} min={0} max={0.5} step={STEP.churn_prob}
                    format={(v) => pct(v, 0)} defaultValue={defaults.churn_prob}
                    onChange={(v) => setCost("churn_prob", v)} />
            <Slider label="Customer lifetime value" value={costs.clv} min={limits.clv[0]} max={limits.clv[1]}
                    step={STEP.clv} format={m$} defaultValue={defaults.clv} onChange={(v) => setCost("clv", v)} />
            <p className="derived">
              Cost of one wrong block: {m$(costs.investigation_cost)} + {pct(costs.churn_prob, 0)} × {m$(costs.clv)} ={" "}
              <strong>{m$2(B)}</strong>
            </p>
          </div>
          <p className="note">These are assumptions, not measured costs. The settings are kept in the page address,
            so a link reopens them.</p>
        </aside>

        <div className="stack">
          {!ev ? <Loading what="policy outcomes" /> : (
            <div className={`grid grid-4${stale ? " refetching" : ""}`}>
              <Tiles ev={ev} intervals={intervals} m$={m$} />
            </div>
          )}

          <Card
            title="Where the cost policy draws the line"
            subtitle={<>Each dot is a real test transaction. The cheapest action depends on the amount as well as
              the risk, so the thresholds slope: a large payment is stepped up or blocked at a lower P(fraud).
              {fixedRule && showFixed === "show" && <> Dashed lines: the best fixed rule, which uses the same
                thresholds at every amount.</>}
              {!stepupSomewhere && <> <strong>With these costs step-up is never the cheapest action</strong>{" "}
                (its friction is at least the cost of a wrong block, or it stops no fraud).</>}
              {" "}Payments of {money(0, cur)} sit at the left edge.</>}
            actions={fixedRule ? <Toggle label="Fixed rule" value={showFixed} onChange={setShowFixed}
                                         options={[{ value: "show", label: "Fixed rule on" }, { value: "hide", label: "Off" }]} /> : undefined}
            chart={pts.error ? <ErrorBox error={pts.error} /> : !pts.data ? <Loading what="transactions" /> : (
              <DecisionMap costs={costs} points={points} xMax={xMax}
                           fixed={showFixed === "show" ? fixedRule : null}
                           money={m$2} moneyTick={(v) => moneyCompact(v, cur)}
                           genuineNote={`Genuine (random ${pct(pts.data.sampled_genuine_share, 1)} sample)`} />
            )}
            table={<BoundaryTable costs={costs} fixed={fixedRule} m$={m$} />}
          />

          {ev && (
            <Card
              title="What each policy costs with these settings"
              subtitle={<>Test period, {MODEL_NAMES[model] ?? model} scores. Whiskers: 95% bootstrap interval
                {intervals ? "" : " (working it out…)"}.</>}
              chart={<div className={stale ? "refetching" : undefined}>
                <BarChart rows={policyRows(ev.results, intervals, m$)} format={m$}
                          tickFormat={(v) => moneyCompact(v, cur)} xLabel={`Total cost (${meta.currency})`} />
              </div>}
              table={<PolicyTable res={ev.results} m$={m$} />}
            />
          )}
        </div>
      </div>
    </>
  );
}

function Tiles({ ev, intervals, m$ }: { ev: PolicyEvaluate; intervals: PolicyEvaluate["intervals"]; m$: (v: number) => string }) {
  const r = ev.results;
  const cost = r.cost_policy!;
  const two = r.fixed_two_thresholds!;
  const all = r.approve_all!;
  return (
    <>
      <StatTile label="Total cost, cost policy" value={m$(cost.total_cost)}
                detail={<>Best fixed rule {m$(two.total_cost)} · approve everything {m$(all.total_cost)}</>} />
      <SavingTile ev={ev} iv={intervals?.fixed_two_thresholds} m$={m$} />
      <StatTile label="Fraud amount stopped" value={pct(cost.fraud_pesos_stopped_share, 1)}
                detail={<>Of {int(cost.n_fraud)} frauds: {int(cost.fraud_caught_by_block)} blocked,{" "}
                  {int(cost.fraud_sent_to_stepup)} stepped up, {int(cost.fraud_approved)} approved</>} />
      <StatTile label="Genuine customers interrupted" value={int(cost.genuine_stepped_up + cost.genuine_blocked)}
                detail={<>{int(cost.genuine_stepped_up)} stepped up, {int(cost.genuine_blocked)} blocked · best fixed
                  rule {int(two.genuine_stepped_up + two.genuine_blocked)}</>} />
    </>
  );
}

function SavingTile({ ev, iv, m$ }: { ev: PolicyEvaluate; iv?: Interval; m$: (v: number) => string }) {
  const r = ev.results;
  const saving = r.fixed_two_thresholds!.total_cost - r.cost_policy!.total_cost;
  return (
    <StatTile label="Saving vs best fixed rule" value={m$(saving)}
              detail={iv ? <>95% interval {m$(iv.extra_cost_vs_cost_policy_ci95[0]!)} to{" "}
                {m$(iv.extra_cost_vs_cost_policy_ci95[1]!)}.{" "}
                {significance(iv.extra_cost_vs_cost_policy_ci95, iv.share_cheaper_than_cost_policy)}</>
                : "Working out the 95% interval…"} />
  );
}

function BoundaryTable({ costs, fixed, m$ }: { costs: Costs; fixed: FixedRule | null; m$: (v: number) => string }) {
  return (
    <table className="data">
      <thead>
        <tr>
          <th className="num">Amount</th><th className="num">Approve below</th><th>Step-up</th>
          <th className="num">Block at or above</th>
        </tr>
      </thead>
      <tbody>
        {TABLE_AMOUNTS.map((a) => {
          const [lo, hi] = boundary(a, costs);
          return (
            <tr key={a}>
              <td className="num">{m$(a)}</td><td className="num">{prob(lo)}</td>
              <td>{hi > lo ? `${prob(lo)} to ${prob(hi)}` : "never cheapest"}</td>
              <td className="num">{prob(hi)}</td>
            </tr>
          );
        })}
        {fixed && (
          <tr className="emph">
            <td className="num">Any (best fixed rule)</td>
            <td className="num">{prob(fixed.t_stepup ?? fixed.t_block)}</td>
            <td>{fixed.t_stepup != null ? `${prob(fixed.t_stepup)} to ${prob(fixed.t_block)}` : "never"}</td>
            <td className="num">{prob(fixed.t_block)}</td>
          </tr>
        )}
      </tbody>
    </table>
  );
}
