import { useState } from "react";
import { Link } from "react-router-dom";
import { api, useMeta, useScore, useTransactions, type Meta, type ScoreOut, type TxQuery } from "../api/client";
import { BarChart } from "../charts/BarChart";
import { RectKey } from "../charts/common";
import { ACTION_COLORS } from "../charts/DecisionMap";
import { ReasonBars } from "../charts/ReasonBars";
import { ThresholdStrip } from "../charts/ThresholdStrip";
import { Card, ErrorBox, Loading, Toggle } from "../components/ui";
import { clock, int, money, pct, prob } from "../format";
import { ACTIONS, ACTION_NAMES, blockCost, decide, type Action, type Costs } from "../policy";
import { useCosts } from "../useCosts";

const PAGE = 12;
type Only = "all" | "fraud" | "genuine";

export function DecidePage() {
  const meta = useMeta();
  if (meta.error) return <ErrorBox error={meta.error} />;
  if (!meta.data) return <Loading what="settings" />;
  return <DecideView meta={meta.data} />;
}

function DecideView({ meta }: { meta: Meta }) {
  const cur = meta.currency_symbol;
  const m$2 = (v: number) => money(v, cur, 2);
  const { costs, changedKeys, carry, search, update } = useCosts(meta);

  // The page opens on a real fraud that the default costs send to step-up
  const starter = useTransactions({ offset: 0, limit: 1, sort: "time", only: "fraud", decision: "step_up" });
  const fromUrl = Number(search.get("row"));
  const rowId = Number.isInteger(fromUrl) && search.has("row") ? fromUrl : starter.data?.rows[0]?.row_id ?? null;
  const select = (id: number) => update("row", String(id));
  const score = useScore(rowId, costs);

  return (
    <>
      <header className="page-head">
        <h1>Decide</h1>
        <p>
          Pick a real transaction from the held-out test period and see how the engine decides it: the risk score,
          what each action is expected to cost, and which features moved the score. This dataset's features are
          anonymised (V1–V28), so a hand-typed transaction can't be scored here; the API accepts one at{" "}
          <code>POST /api/score</code>.
        </p>
        <div style={{ marginTop: 10 }}>
          <span className="badge">
            {changedKeys.length ? `Costs from the Policy page (${changedKeys.length} changed)` : "Default costs"}
          </span>
          <Link className="badge" to={`/policy${carry}`}>Change costs</Link>
          <span className="badge">Scores and reasons: LightGBM</span>
        </div>
      </header>

      <div className="decide-layout">
        <Picker costs={costs} selected={rowId} onSelect={select} money={m$2} />
        <div className="stack">
          {score.error ? <ErrorBox error={score.error} /> : !score.data ? <Loading what="the decision" /> : (
            <div className={`stack${score.isPlaceholderData ? " refetching" : ""}`}>
              <Verdict s={score.data} money={m$2} />
              <div className="grid grid-2">
                <Card title="Expected cost of each action"
                      subtitle="The engine picks the cheapest. Costs are expected values: they weigh each outcome by P(fraud)."
                      chart={<CostBars s={score.data} money={m$2} cur={cur} />}
                      table={<CostFormulaTable s={score.data} costs={costs} money={m$2} />} />
                <Card title="What moved the score"
                      subtitle="Top five SHAP contributions for this transaction, in log-odds. V1–V28 are anonymised components."
                      chart={<ReasonBars rows={score.data.reasons} />}
                      table={<ReasonTable s={score.data} />} />
              </div>
            </div>
          )}
        </div>
      </div>
    </>
  );
}

function Verdict({ s, money: m }: { s: ScoreOut; money: (v: number) => string }) {
  const d = s.decision as Action;
  return (
    <section className="card" aria-label="Decision">
      <div className="verdict">
        <div>
          <div className="label">Transaction</div>
          <div className="verdict-value">#{s.row_id} · {m(s.amount)}</div>
        </div>
        <div>
          <div className="label">P(fraud)</div>
          <div className="verdict-value">{prob(s.p_fraud)}</div>
        </div>
        <div>
          <div className="label">Decision</div>
          <div className="verdict-value"><RectKey color={ACTION_COLORS[d]} /> {ACTION_NAMES[d]}</div>
        </div>
        <div>
          <div className="label">What it really was</div>
          <div className="verdict-value">{s.is_fraud == null ? "unknown" : s.is_fraud ? "Fraud" : "Genuine"}</div>
          <div className="detail">Test label; the model never saw it</div>
        </div>
      </div>
      <ThresholdStrip p={s.p_fraud} lo={s.p_low} hi={s.p_high} decision={d} />
      <p className="note" style={{ margin: "4px 0 0" }}>
        At {m(s.amount)}: approve below {prob(s.p_low)}
        {s.p_high > s.p_low ? <>, step-up from {prob(s.p_low)} to {prob(s.p_high)}</> : <>, step-up never cheapest</>},
        block at or above {prob(s.p_high)}. Bigger amounts move both thresholds down.
      </p>
    </section>
  );
}

function CostBars({ s, money: m, cur }: { s: ScoreOut; money: (v: number) => string; cur: string }) {
  const e = s.expected_costs as Record<Action, number>;
  const max = Math.max(...ACTIONS.map((a) => e[a]));
  return (
    <BarChart labelWidth={90} format={m} tickFormat={(v) => money(v, cur, max < 10 ? 1 : 0)} xLabel="Expected cost"
              rows={ACTIONS.map((a) => ({
                id: a, label: ACTION_NAMES[a], value: e[a], emphasis: a === s.decision,
                tooltip: [{ key: <RectKey color={ACTION_COLORS[a]} />, value: m(e[a]),
                            name: a === s.decision ? "cheapest" : "expected cost" }],
              }))} />
  );
}

function CostFormulaTable({ s, costs, money: m }: { s: ScoreOut; costs: Costs; money: (v: number) => string }) {
  const p = s.p_fraud, a = s.amount, L = costs.liability, F = costs.stepup_friction, c = costs.stepup_catch_rate;
  const B = blockCost(costs);
  const e = s.expected_costs as Record<Action, number>;
  const rows: [Action, string][] = [
    ["approve", `p × L × a = ${prob(p)} × ${pct(L, 0)} × ${m(a)}`],
    ["step_up", `(1 − p) × F + p × (1 − c) × L × a = ${prob(1 - p)} × ${m(F)} + ${prob(p)} × ${pct(1 - c, 0)} × ${pct(L, 0)} × ${m(a)}`],
    ["block", `(1 − p) × B = ${prob(1 - p)} × ${m(B)}`],
  ];
  return (
    <table className="data">
      <thead><tr><th>Action</th><th>Expected cost</th><th className="num">Total</th></tr></thead>
      <tbody>{rows.map(([act, f]) => (
        <tr key={act} className={act === s.decision ? "emph" : undefined}>
          <td>{ACTION_NAMES[act]}</td><td className="formula">{f}</td><td className="num">{m(e[act])}</td>
        </tr>
      ))}</tbody>
    </table>
  );
}

function ReasonTable({ s }: { s: ScoreOut }) {
  return (
    <table className="data">
      <thead><tr><th>Feature</th><th className="num">Value</th><th className="num">SHAP (log-odds)</th><th>Effect</th></tr></thead>
      <tbody>{s.reasons.map((r) => (
        <tr key={r.feature}><td>{r.label}</td><td className="num">{r.value}</td>
          <td className="num">{r.shap >= 0 ? "+" : "−"}{Math.abs(r.shap).toFixed(3)}</td><td>{r.direction}</td></tr>
      ))}</tbody>
    </table>
  );
}

function Picker({ costs, selected, onSelect, money: m }: {
  costs: Costs; selected: number | null; onSelect: (id: number) => void; money: (v: number) => string;
}) {
  const [only, setOnly] = useState<Only>("all");
  const [sort, setSort] = useState<"time" | "risk">("risk");
  const [offset, setOffset] = useState(0);
  const [randomError, setRandomError] = useState<string | null>(null);
  const q: TxQuery = { offset, limit: PAGE, sort, only: only === "all" ? undefined : only };
  const list = useTransactions(q);
  const total = list.data?.total ?? 0;

  const random = async (kind: "fraud" | "genuine") => {
    setRandomError(null);
    try {
      const n = (await api.transactions({ offset: 0, limit: 1, sort: "time", only: kind })).total;
      const row = (await api.transactions({ offset: Math.floor(Math.random() * n), limit: 1, sort: "time", only: kind })).rows[0];
      if (row) onSelect(row.row_id);
    } catch (e) {
      setRandomError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <section className="card picker" aria-label="Test transactions">
      <div className="controls-head">
        <h2>Test transactions</h2>
        <div className="card-actions">
          <button className="btn" onClick={() => random("fraud")}>Random fraud</button>
          <button className="btn" onClick={() => random("genuine")}>Random genuine</button>
        </div>
      </div>
      <div className="card-actions" style={{ margin: "10px 0" }}>
        <Toggle label="Show" value={only} onChange={(v) => { setOnly(v); setOffset(0); }}
                options={[{ value: "all", label: "All" }, { value: "fraud", label: "Fraud" }, { value: "genuine", label: "Genuine" }]} />
        <Toggle label="Sort" value={sort} onChange={(v) => { setSort(v); setOffset(0); }}
                options={[{ value: "risk", label: "Highest risk" }, { value: "time", label: "Time" }]} />
      </div>
      {randomError && <p className="note" role="alert">{randomError}</p>}
      {list.error ? <ErrorBox error={list.error} /> : !list.data ? <Loading what="transactions" /> : (
        <>
          <table className={`data pick${list.isPlaceholderData ? " refetching" : ""}`}>
            <thead><tr><th>Time</th><th className="num">Amount</th><th className="num">P(fraud)</th><th>Decision</th><th>Was</th></tr></thead>
            <tbody>
              {list.data.rows.map((r) => {
                const d = decide(r.p_fraud, r.amount, costs);
                const isSel = r.row_id === selected;
                return (
                  <tr key={r.row_id} className={isSel ? "selected" : undefined} aria-selected={isSel}
                      tabIndex={0} onClick={() => onSelect(r.row_id)}
                      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(r.row_id); } }}>
                    <td>{clock(r.time)}</td><td className="num">{m(r.amount)}</td><td className="num">{prob(r.p_fraud)}</td>
                    <td><RectKey color={ACTION_COLORS[d]} /> {ACTION_NAMES[d]}</td>
                    <td>{r.is_fraud ? "Fraud" : "–"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div className="pager">
            <button className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
            <span className="note">{int(offset + 1)}–{int(Math.min(offset + PAGE, total))} of {int(total)}</span>
            <button className="btn" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>Next</button>
          </div>
        </>
      )}
    </section>
  );
}
