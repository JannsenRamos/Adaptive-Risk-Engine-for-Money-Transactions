import { useState } from "react";
import { useMeta, useResults, type Outcome, type Results } from "../api/client";
import { BarChart, type BarRow } from "../charts/BarChart";
import { DotPlot } from "../charts/DotPlot";
import { LineChart } from "../charts/LineChart";
import { RectKey } from "../charts/common";
import { nearestIndex } from "../charts/scales";
import { Card, ErrorBox, Loading, StatTile, Toggle } from "../components/ui";
import { MODEL_NAMES, PERIOD_NAMES, POLICY_NAMES, fixed, int, money, moneyCompact, pct, prob } from "../format";

const POLICY_ORDER = ["cost_policy", "fixed_two_thresholds", "fixed_threshold", "rule_block", "approve_all"];
const MODEL_COLORS: Record<string, string> = { lgbm: "var(--series-1)", logreg: "var(--series-2)" };

export function ResultsPage() {
  const results = useResults();
  const meta = useMeta();
  if (results.error) return <ErrorBox error={results.error} />;
  if (!results.data || !meta.data) return <Loading what="results" />;
  return <ResultsView r={results.data} timeUnit={meta.data.time_unit} />;
}

function ResultsView({ r, timeUnit }: { r: Results; timeUnit: string }) {
  const [model, setModel] = useState<string>("lgbm");
  const cur = r.currency_symbol;
  const m$ = (v: number) => money(v, cur);
  const pol = r.policy[model] ?? r.policy.lgbm!;
  const res = pol.results;
  const cost = res.cost_policy!;
  const two = res.fixed_two_thresholds!;
  const iv2 = pol.intervals.fixed_two_thresholds!;
  const lg = r.models.lgbm!;
  const lr = r.models.logreg!;
  const test = r.test_period;

  return (
    <>
      <header className="page-head">
        <h1>Results</h1>
        <p>
          Real transactions from the later, held-out period ({timeUnit}{" "}
          {fmtSpan(test.first_step, test.last_step)}). The model never saw these hours. Nothing on this
          page comes from scenario mode.
        </p>
        <div style={{ marginTop: 10 }}>
          <span className="badge">{r.dataset_title}</span>
          <span className="badge">Model {r.model_version}</span>
          <span className="badge">Built {new Date(r.created_at).toLocaleString()}</span>
        </div>
      </header>

      <div className="stack">
        <div className="grid grid-4">
          <StatTile label="Cost on the test period, cost policy" value={m$(cost.total_cost)}
                    detail={<>Best fixed rule: {m$(two.total_cost)} · approve everything: {m$(res.approve_all!.total_cost)}</>} />
          <StatTile label="Saving vs best fixed two-threshold rule" value={m$(two.total_cost - cost.total_cost)}
                    detail={<>95% interval {m$(iv2.extra_cost_vs_cost_policy_ci95[0]!)} to {m$(iv2.extra_cost_vs_cost_policy_ci95[1]!)}.
                      {" "}{significance(iv2.extra_cost_vs_cost_policy_ci95, iv2.share_cheaper_than_cost_policy)}</>} />
          <StatTile label="Fraud amount stopped" value={pct(cost.fraud_pesos_stopped_share, 1)}
                    detail={<>{m$(cost.fraud_pesos_stopped)} of {m$(cost.fraud_pesos_total)} · {int(cost.stepped_up)} stepped up, {int(cost.blocked)} blocked</>} />
          <StatTile label="PR-AUC, LightGBM" value={fixed(lg.pr_auc, 2)}
                    detail={<>95% CI {fixed(lg.pr_auc_ci95[0]!, 2)} to {fixed(lg.pr_auc_ci95[1]!, 2)} · logistic regression {fixed(lr.pr_auc, 2)} · random {pct(r.baselines.base_rate_pr_auc)}</>} />
        </div>

        <Card
          title="What each policy costs on the test period"
          subtitle={<>Fraud loss plus friction plus wrongly blocked customers, in {r.currency}. Fixed thresholds were
            tuned on the calibration period, then applied unchanged. Whiskers: 95% bootstrap interval.</>}
          actions={<Toggle label="Model" value={model} onChange={setModel}
                           options={Object.keys(r.policy).map((k) => ({ value: k, label: MODEL_NAMES[k] ?? k }))} />}
          chart={<BarChart rows={policyRows(res, pol.intervals, m$)} format={m$}
                           tickFormat={(v) => moneyCompact(v, cur)} xLabel={`Total cost (${r.currency})`} />}
          table={<PolicyTable res={res} m$={m$} />}
        />

        <div className="grid grid-2">
          <Card title="Precision and recall"
                subtitle={<>How well each model ranks fraud above genuine transactions. A random ranking sits at the
                  fraud rate, {pct(test.fraud_rate)}.</>}
                chart={<PRChart r={r} />} table={<PRTable r={r} />} />
          <Card title="Calibration: predicted vs observed fraud rate"
                subtitle="Test transactions in ten equal-size groups by LightGBM's P(fraud). The policy multiplies these probabilities by amounts, so they need to be right."
                chart={<CalibrationChart r={r} />} table={<CalibrationTable r={r} />} />
        </div>

        <div className="grid grid-2">
          <Card title="What drives the score"
                subtitle="Mean absolute SHAP value on test transactions, LightGBM. Most features in this dataset are anonymised."
                chart={<ShapChart r={r} />} table={<ShapTable r={r} />} />
          <Card title="Time split" subtitle="No shuffling: trained on earlier hours, tested on later ones."
                table={<PeriodTable r={r} timeUnit={timeUnit} />} />
        </div>

        <Card title="Does the saving hold under other costs?"
              subtitle={<>The comparison re-run for other step-up friction costs and liability shares, LightGBM. Fixed rules
                re-tuned on the calibration period each time. Positive saving: the cost policy is cheaper.</>}
              table={<SensitivityTable r={r} />} />

        <Card title="About this data" table={<ul className="notes">{r.notes.map((n) => <li key={n}>{n}</li>)}</ul>} />
      </div>
    </>
  );
}

function fmtSpan(a?: number | null, b?: number | null) {
  return a == null || b == null ? "" : `${Math.floor(a)}–${Math.ceil(b)}`;
}

function significance(ci: number[], shareCheaper: number) {
  const lo = ci[0] ?? 0;
  if (lo > 0) return "Clear of zero: the saving holds at 95%.";
  return `Includes zero: the fixed rule was cheaper in ${pct(shareCheaper, 0)} of resamples.`;
}

function policyRows(res: Record<string, Outcome>, intervals: Results["policy"][string]["intervals"],
                    m$: (v: number) => string): BarRow[] {
  return POLICY_ORDER.filter((k) => res[k]).map((k) => {
    const o = res[k]!;
    const ci = intervals[k]?.total_cost_ci95;
    return {
      id: k, label: POLICY_NAMES[k] ?? k, value: o.total_cost, emphasis: k === "cost_policy",
      ci: ci ? [ci[0]!, ci[1]!] as [number, number] : undefined,
      tooltip: [
        { key: <RectKey color="var(--series-1)" />, value: m$(o.total_cost), name: "total" },
        { key: <span />, value: m$(o.provider_fraud_loss), name: "fraud loss" },
        { key: <span />, value: m$(o.friction_cost), name: "step-up friction" },
        { key: <span />, value: m$(o.wrong_block_cost), name: "wrongly blocked" },
        ...(ci ? [{ key: <span />, value: `${m$(ci[0]!)} to ${m$(ci[1]!)}`, name: "95% interval" }] : []),
      ],
    };
  });
}

function PolicyTable({ res, m$ }: { res: Record<string, Outcome>; m$: (v: number) => string }) {
  return (
    <table className="data">
      <thead>
        <tr>
          <th>Policy</th><th className="num">Total cost</th><th className="num">Fraud loss</th>
          <th className="num">Friction</th><th className="num">Wrong blocks</th><th className="num">Fraud stopped</th>
          <th className="num">Stepped up</th><th className="num">Blocked</th><th className="num">Genuine affected</th>
        </tr>
      </thead>
      <tbody>
        {POLICY_ORDER.filter((k) => res[k]).map((k) => {
          const o = res[k]!;
          return (
            <tr key={k} className={k === "cost_policy" ? "emph" : undefined}>
              <td>{POLICY_NAMES[k] ?? k}{o.t_block != null && <span className="note"> (block ≥ {prob(o.t_block)}{o.t_stepup != null ? `, step-up ≥ ${prob(o.t_stepup)}` : ""})</span>}</td>
              <td className="num">{m$(o.total_cost)}</td><td className="num">{m$(o.provider_fraud_loss)}</td>
              <td className="num">{m$(o.friction_cost)}</td><td className="num">{m$(o.wrong_block_cost)}</td>
              <td className="num">{pct(o.fraud_pesos_stopped_share, 1)}</td><td className="num">{int(o.stepped_up)}</td>
              <td className="num">{int(o.blocked)}</td><td className="num">{int(o.genuine_stepped_up + o.genuine_blocked)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

const PR_MODELS = ["lgbm", "logreg"];

function PRChart({ r }: { r: Results }) {
  const series = PR_MODELS.filter((k) => r.pr_curves[k]).map((k) => ({
    id: k, name: `${MODEL_NAMES[k]} (${fixed(r.models[k]!.pr_auc, 2)})`, color: MODEL_COLORS[k]!,
    points: r.pr_curves[k]!.recall.map((x, i) => ({ x, y: r.pr_curves[k]!.precision[i]! })),
  }));
  const base = r.baselines.base_rate_pr_auc;
  return (
    <LineChart series={series}
               refs={[{ id: "base", name: `Random ranking (${pct(base)})`, points: [{ x: 0, y: base }, { x: 1, y: base }] }]}
               x={{ type: "linear", domain: [0, 1], label: "Recall: share of frauds caught", format: (v) => fixed(v, 1) }}
               y={{ type: "linear", domain: [0, 1], label: "Precision", format: (v) => fixed(v, 2) }}
               title={(x) => `Recall ${fixed(x, 2)}`} />
  );
}

function PRTable({ r }: { r: Results }) {
  const at = [0.5, 0.6, 0.7, 0.8, 0.9];
  const precisionAt = (k: string, rec: number) => {
    const c = r.pr_curves[k]!;
    const pts = c.recall.map((x, i) => ({ x, y: c.precision[i]! })).sort((a, b) => a.x - b.x);
    return pts[nearestIndex(pts.map((p) => p.x), rec)]!.y;
  };
  return (
    <table className="data">
      <thead><tr><th>Recall</th>{PR_MODELS.map((k) => <th key={k} className="num">{MODEL_NAMES[k]} precision</th>)}</tr></thead>
      <tbody>
        {at.map((rec) => (
          <tr key={rec}><td>{fixed(rec, 1)}</td>{PR_MODELS.map((k) => <td key={k} className="num">{fixed(precisionAt(k, rec), 3)}</td>)}</tr>
        ))}
        <tr><td>PR-AUC</td>{PR_MODELS.map((k) => <td key={k} className="num">{fixed(r.models[k]!.pr_auc, 3)}</td>)}</tr>
      </tbody>
    </table>
  );
}

function calibrationData(r: Results) {
  const c = r.calibration.lgbm!;
  const vals = [...c.mean_predicted, ...c.fraction_fraud].filter((v) => v > 0);
  const lo = Math.pow(10, Math.floor(Math.log10(Math.min(...vals))));
  const hi = Math.pow(10, Math.ceil(Math.log10(Math.max(...vals))));
  const perBin = r.test_period.rows / c.mean_predicted.length;
  return { c, domain: [lo, hi] as [number, number], perBin };
}

function CalibrationChart({ r }: { r: Results }) {
  const { c, domain, perBin } = calibrationData(r);
  return (
    <DotPlot categories={c.mean_predicted.map((_, i) => String(i + 1))}
             series={[
               { id: "pred", name: "Predicted", color: "var(--series-1)", values: c.mean_predicted },
               { id: "obs", name: "Observed", color: "var(--series-2)", values: c.fraction_fraud },
             ]}
             yDomain={domain} yLabel="Fraud rate" xLabel="Risk group (1 = lowest)" format={prob}
             detail={(i) => `≈${int(perBin)} transactions, ≈${fixed(perBin * c.mean_predicted[i]!, 1)} frauds expected`} />
  );
}

function CalibrationTable({ r }: { r: Results }) {
  const { c, perBin } = calibrationData(r);
  return (
    <table className="data">
      <thead><tr><th>Risk group</th><th className="num">Predicted rate</th><th className="num">Observed rate</th><th className="num">Frauds expected (≈)</th></tr></thead>
      <tbody>
        {c.mean_predicted.map((p, i) => (
          <tr key={i}><td>{i + 1}</td><td className="num">{prob(p)}</td><td className="num">{prob(c.fraction_fraud[i]!)}</td>
            <td className="num">{fixed(perBin * p, 1)}</td></tr>
        ))}
      </tbody>
    </table>
  );
}

function ShapChart({ r }: { r: Results }) {
  const top = r.shap_global.slice(0, 10);
  return (
    <BarChart labelWidth={150} format={(v) => fixed(v, 2)} tickFormat={(v) => fixed(v, 1)}
              xLabel="Mean |SHAP| (log-odds)"
              rows={top.map((s) => ({ id: s.feature, label: s.label, value: s.mean_abs_shap }))} />
  );
}

function ShapTable({ r }: { r: Results }) {
  return (
    <table className="data">
      <thead><tr><th>#</th><th>Feature</th><th className="num">Mean |SHAP|</th></tr></thead>
      <tbody>{r.shap_global.map((s, i) => (
        <tr key={s.feature}><td>{i + 1}</td><td>{s.label}</td><td className="num">{fixed(s.mean_abs_shap, 3)}</td></tr>
      ))}</tbody>
    </table>
  );
}

function PeriodTable({ r, timeUnit }: { r: Results; timeUnit: string }) {
  return (
    <table className="data">
      <thead><tr><th>Period</th><th>{timeUnit.charAt(0).toUpperCase() + timeUnit.slice(1)}</th><th className="num">Transactions</th><th className="num">Frauds</th><th className="num">Fraud rate</th></tr></thead>
      <tbody>{r.periods.map((p) => (
        <tr key={p.period} className={p.period === "test" ? "emph" : undefined}>
          <td>{PERIOD_NAMES[p.period] ?? p.period}</td><td>{fmtSpan(p.first_step, p.last_step)}</td>
          <td className="num">{int(p.rows)}</td><td className="num">{int(p.fraud)}</td><td className="num">{pct(p.fraud_rate)}</td>
        </tr>
      ))}</tbody>
    </table>
  );
}

function SensitivityTable({ r }: { r: Results }) {
  const m$ = (v: number) => money(v, r.currency_symbol);
  return (
    <table className="data">
      <thead>
        <tr>
          <th className="num">Step-up friction</th><th className="num">Liability</th>
          <th className="num">Cost policy</th><th className="num">Best fixed rule (two thresholds)</th>
          <th className="num">Saving</th><th>95% interval of saving</th><th className="num">Stepped up</th>
        </tr>
      </thead>
      <tbody>{r.sensitivity.map((s) => {
        const [lo, hi] = s.extra_cost_fixed2_vs_policy_ci95 as [number, number];
        return (
          <tr key={`${s.stepup_friction}-${s.liability}`}>
            <td className="num">{money(s.stepup_friction, r.currency_symbol, 2)}</td><td className="num">{pct(s.liability, 0)}</td>
            <td className="num">{m$(s.cost_policy_total)}</td><td className="num">{m$(s.fixed_two_thresholds_total)}</td>
            <td className="num">{m$(s.fixed_two_thresholds_total - s.cost_policy_total)}</td>
            <td>{m$(lo)} to {m$(hi)}{lo > 0 ? " · holds" : " · includes zero"}</td>
            <td className="num">{int(s.cost_policy_stepped_up)}</td>
          </tr>
        );
      })}</tbody>
    </table>
  );
}

