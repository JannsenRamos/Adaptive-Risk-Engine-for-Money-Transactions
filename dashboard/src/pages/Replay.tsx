import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, useEvaluate, useMeta, type Meta, type TxRow } from "../api/client";
import { RectKey } from "../charts/common";
import { ACTION_COLORS } from "../charts/DecisionMap";
import { LineChart } from "../charts/LineChart";
import { niceMax } from "../charts/scales";
import { Card, ErrorBox, Loading, StatTile, Toggle } from "../components/ui";
import { MODEL_NAMES, clock, int, money, moneyCompact, pct, prob } from "../format";
import { ACTION_NAMES, fixedAction, rowCost, type Action, type Costs } from "../policy";
import { useCosts } from "../useCosts";

const CHUNK = 5000;
const BIN_HOURS = 1 / 6;          // chart points every 10 minutes
const FRAME_MS = 66;              // redraw about 15 times a second
type Speed = "60" | "600" | "3600";
const SPEEDS: { value: Speed; label: string }[] = [
  { value: "60", label: "1 min/s" }, { value: "600", label: "10 min/s" }, { value: "3600", label: "1 h/s" },
];
// Neutral inks: blue/aqua/orange already mean approve/step-up/block on this page
const POLICY_COLORS = { cost: "var(--text-primary)", fixed: "var(--text-secondary)" };

export function ReplayPage() {
  const meta = useMeta();
  if (meta.error) return <ErrorBox error={meta.error} />;
  if (!meta.data) return <Loading what="settings" />;
  return <ReplayView meta={meta.data} />;
}

/** Index of the first row with time > t (rows sorted by time). */
function upperBound(times: Float64Array, n: number, t: number): number {
  let lo = 0, hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((times[mid] as number) <= t) lo = mid + 1; else hi = mid;
  }
  return lo;
}

/** Every test row in time order, fetched in chunks; restarts when costs or model change. */
function useAllRows(model: string, costs: Costs, key: string) {
  const [rows, setRows] = useState<TxRow[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    let cancelled = false;
    setRows([]); setTotal(null); setError(null);
    (async () => {
      try {
        let offset = 0, n = Infinity;
        while (offset < n && !cancelled) {
          const page = await api.replay({ model, params: costs, offset, limit: CHUNK });
          if (cancelled) return;
          n = page.total;
          setTotal(n);
          setRows((prev) => prev.concat(page.rows));
          offset += page.rows.length;
          if (!page.rows.length) break;
        }
      } catch (e) {
        if (!cancelled) setError(e);
      }
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, key]);
  return { rows, total, error };
}

function ReplayView({ meta }: { meta: Meta }) {
  const cur = meta.currency_symbol;
  const m$ = (v: number) => money(v, cur);
  const { costs, model, changedKeys, carry } = useCosts(meta);
  const costsKey = Object.values(costs).join(",");
  const test = meta.periods.find((p) => p.period === "test")!;
  const start = Math.floor(test.first_step ?? 0);
  // last_step is the last whole hour that has rows, so the period runs to the end of that hour
  const end = Math.floor(test.last_step ?? start) + 1;

  const ev = useEvaluate(model, costs, false);
  const two = ev.data?.results.fixed_two_thresholds;
  const { rows, total, error } = useAllRows(model, costs, costsKey);

  // Running totals for each policy, one entry per row
  const cum = useMemo(() => {
    const n = rows.length;
    const times = new Float64Array(n);
    const cost = new Float64Array(n), fixed = new Float64Array(n), all = new Float64Array(n);
    const counts = { approve: new Int32Array(n), step_up: new Int32Array(n), block: new Int32Array(n) };
    const fraudSeen = new Int32Array(n), fraudPesos = new Float64Array(n), stopped = new Float64Array(n);
    const genuineHit = new Int32Array(n), fixedGenuineHit = new Int32Array(n);
    const c = { cost: 0, fixed: 0, all: 0, a: 0, s: 0, b: 0, fs: 0, fp: 0, st: 0, gh: 0, fgh: 0 };
    for (let i = 0; i < n; i++) {
      const r = rows[i]!;
      const fraud = r.is_fraud === 1;
      const d = r.decision as Action;
      times[i] = r.time;
      c.cost += rowCost(d, fraud, r.amount, costs);
      if (two?.t_block != null) {
        const f = fixedAction(r.p_fraud, two.t_block, two.t_stepup);
        c.fixed += rowCost(f, fraud, r.amount, costs);
        if (!fraud && f !== "approve") c.fgh++;
      }
      c.all += rowCost("approve", fraud, r.amount, costs);
      if (d === "approve") c.a++; else if (d === "step_up") c.s++; else c.b++;
      if (fraud) {
        c.fs++; c.fp += r.amount;
        c.st += d === "block" ? r.amount : d === "step_up" ? costs.stepup_catch_rate * r.amount : 0;
      } else if (d !== "approve") c.gh++;
      cost[i] = c.cost; fixed[i] = c.fixed; all[i] = c.all;
      counts.approve[i] = c.a; counts.step_up[i] = c.s; counts.block[i] = c.b;
      fraudSeen[i] = c.fs; fraudPesos[i] = c.fp; stopped[i] = c.st;
      genuineHit[i] = c.gh; fixedGenuineHit[i] = c.fgh;
    }
    return { n, times, cost, fixed, all, counts, fraudSeen, fraudPesos, stopped, genuineHit, fixedGenuineHit };
  }, [rows, two?.t_block, two?.t_stepup, costs]);

  // Playback clock, in hours since the first transaction
  const [t, setT] = useState(start);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<Speed>("600");
  const [feedAll, setFeedAll] = useState<"flagged" | "all">("flagged");
  const [showAll, setShowAll] = useState<"off" | "on">("off");
  const loadedUntil = cum.n ? (cum.times[cum.n - 1] as number) : start;
  const complete = total !== null && cum.n >= total;
  const limit = complete ? end : loadedUntil;

  const tRef = useRef(t);
  tRef.current = t;
  useEffect(() => { setT(start); setPlaying(false); }, [costsKey, model, start]);
  useEffect(() => {
    if (!playing) return;
    let raf = 0, last = performance.now(), lastDraw = last, clockNow = tRef.current;
    const tick = (now: number) => {
      clockNow = Math.min(limit, clockNow + ((now - last) / 1000) * (Number(speed) / 3600));
      last = now;
      if (now - lastDraw >= FRAME_MS || clockNow >= limit) { setT(clockNow); lastDraw = now; }
      if (clockNow >= end) { setPlaying(false); return; }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, limit, end]);

  const k = upperBound(cum.times, cum.n, t);       // rows processed so far
  const at = (arr: Float64Array | Int32Array) => (k ? (arr[k - 1] as number) : 0);
  const buffering = playing && !complete && t >= loadedUntil;

  const bins = useMemo(() => {
    const out: number[] = [];
    for (let x = start; x <= end + 1e-9; x += BIN_HOURS) out.push(x);
    return out;
  }, [start, end]);
  const pts = (arr: Float64Array) => [
    ...bins.filter((x) => x < t).map((x) => {
      const i = upperBound(cum.times, cum.n, x);
      return { x, y: i ? (arr[i - 1] as number) : 0 };
    }),
    { x: t, y: at(arr) },
  ];
  // Fixed y-axis from the end-of-period totals, so the lines grow into it
  const res = ev.data?.results;
  const yMax = niceMax(Math.max(1, res?.cost_policy?.total_cost ?? 0, res?.fixed_two_thresholds?.total_cost ?? 0,
                                showAll === "on" ? res?.approve_all?.total_cost ?? 0 : 0) * 1.05, 4);

  const feed = useMemo(() => {
    const out: TxRow[] = [];
    for (let i = k - 1; i >= 0 && out.length < 10; i--) {
      const r = rows[i]!;
      if (feedAll === "all" || r.decision !== "approve" || r.is_fraud) out.push(r);
    }
    return out;
  }, [k, rows, feedAll]);

  if (error) return <ErrorBox error={error} />;

  return (
    <>
      <header className="page-head">
        <h1>Replay</h1>
        <p>
          The held-out test period played back in time order, with every decision the engine makes and what it has
          cost so far. These are real transactions; the labels are only used to count the cost afterwards.
        </p>
        <div style={{ marginTop: 10 }}>
          <span className="badge">{MODEL_NAMES[model] ?? model}</span>
          <span className="badge">
            {changedKeys.length ? `Costs from the Policy page (${changedKeys.length} changed)` : "Default costs"}
          </span>
          <Link className="badge" to={`/policy${carry}`}>Change costs</Link>
        </div>
      </header>

      <div className="stack">
        <section className="card replay-bar" aria-label="Playback">
          <button className="btn btn-primary" onClick={() => {
            if (t >= end) setT(start);
            setPlaying(!playing);
          }} disabled={!cum.n}>{playing ? "Pause" : t >= end ? "Play again" : "Play"}</button>
          <button className="btn" onClick={() => { setPlaying(false); setT(start); }}>Restart</button>
          <button className="btn" onClick={() => { setPlaying(false); setT(limit); }} disabled={!cum.n}>Skip to end</button>
          <Toggle label="Speed" value={speed} onChange={setSpeed} options={SPEEDS} />
          <input type="range" className="scrub" aria-label="Replay position" min={start} max={end} step={1 / 60}
                 value={t} onChange={(e) => { setPlaying(false); setT(Math.min(limit, Number(e.target.value))); }} />
          <span className="note" aria-live="off">
            {clock(t)}
            {!complete && <> · loading {total ? pct(cum.n / total, 0) : "…"}</>}
            {buffering && " (waiting for data)"}
          </span>
        </section>

        <div className="grid grid-4">
          <StatTile label="Transactions processed" value={int(k)}
                    detail={<>{int(at(cum.counts.approve))} approved, {int(at(cum.counts.step_up))} stepped up,{" "}
                      {int(at(cum.counts.block))} blocked{total ? ` · of ${int(total)}` : ""}</>} />
          <StatTile label="Cost so far, cost policy" value={m$(at(cum.cost))}
                    detail={<>Best fixed rule {m$(at(cum.fixed))} · approve everything {m$(at(cum.all))}</>} />
          <StatTile label="Fraud amount stopped" value={at(cum.fraudPesos) ? pct(at(cum.stopped) / at(cum.fraudPesos), 1) : "–"}
                    detail={<>{m$(at(cum.stopped))} of {m$(at(cum.fraudPesos))} · {int(at(cum.fraudSeen))} frauds so far</>} />
          <StatTile label="Genuine customers interrupted" value={int(at(cum.genuineHit))}
                    detail={<>Best fixed rule {int(at(cum.fixedGenuineHit))}</>} />
        </div>

        <div className="grid replay-grid">
          <Card title="Cost so far"
                subtitle={<>Fraud loss plus friction plus wrongly blocked customers, in {meta.currency}. The best fixed
                  rule uses thresholds tuned on the calibration period
                  {two?.t_block != null && <> (step-up ≥ {prob(two.t_stepup ?? two.t_block)}, block ≥ {prob(two.t_block)})</>}.</>}
                actions={<Toggle label="Approve everything line" value={showAll} onChange={setShowAll}
                                 options={[{ value: "off", label: "Two policies" }, { value: "on", label: "+ approve everything" }]} />}
                chart={<LineChart
                  series={[
                    { id: "fixed", name: "Best fixed rule", color: POLICY_COLORS.fixed, points: pts(cum.fixed) },
                    { id: "cost", name: "Cost policy", color: POLICY_COLORS.cost, points: pts(cum.cost) },
                  ]}
                  refs={showAll === "on" ? [{ id: "all", name: "Approve everything", points: pts(cum.all) }] : []}
                  x={{ type: "linear", domain: [start, end], label: "Time (test period)", format: (v) => clock(v).slice(-5) }}
                  y={{ type: "linear", domain: [0, yMax], label: `Cost (${meta.currency})`,
                       format: (v) => moneyCompact(v, cur) }}
                  title={(x) => clock(x)} height={300} />}
                table={<CostSoFarTable bins={bins.filter((_, i) => i % 6 === 0)} cum={cum} t={t} m$={m$} />} />

          <Card title="Latest decisions"
                subtitle="Newest first. Click one to see why."
                actions={<Toggle label="Feed" value={feedAll} onChange={setFeedAll}
                                 options={[{ value: "flagged", label: "Flagged and fraud" }, { value: "all", label: "Everything" }]} />}
                table={feed.length ? (
                  <table className="data feed">
                    <thead><tr><th>Time</th><th className="num">Amount</th><th className="num">P(fraud)</th><th>Decision</th><th>Was</th></tr></thead>
                    <tbody>{feed.map((r) => (
                      <tr key={r.row_id}>
                        <td><Link to={`/decide${carry ? `${carry}&` : "?"}row=${r.row_id}`}>{clock(r.time).slice(-5)}</Link></td>
                        <td className="num">{money(r.amount, cur, 2)}</td><td className="num">{prob(r.p_fraud)}</td>
                        <td><RectKey color={ACTION_COLORS[r.decision as Action]} /> {ACTION_NAMES[r.decision as Action]}</td>
                        <td>{r.is_fraud ? "Fraud" : "–"}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                ) : <p className="note">Press Play.</p>} />
        </div>
      </div>
    </>
  );
}

function CostSoFarTable({ bins, cum, t, m$ }: {
  bins: number[]; cum: { n: number; times: Float64Array; cost: Float64Array; fixed: Float64Array; all: Float64Array };
  t: number; m$: (v: number) => string;
}) {
  const shown = [...bins.filter((x) => x < t), t];
  return (
    <table className="data">
      <thead><tr><th>Time</th><th className="num">Cost policy</th><th className="num">Best fixed rule</th><th className="num">Approve everything</th></tr></thead>
      <tbody>{shown.map((x) => {
        const i = upperBound(cum.times, cum.n, x);
        const v = (a: Float64Array) => m$(i ? (a[i - 1] as number) : 0);
        return <tr key={x}><td>{clock(x)}</td><td className="num">{v(cum.cost)}</td><td className="num">{v(cum.fixed)}</td><td className="num">{v(cum.all)}</td></tr>;
      })}</tbody>
    </table>
  );
}
