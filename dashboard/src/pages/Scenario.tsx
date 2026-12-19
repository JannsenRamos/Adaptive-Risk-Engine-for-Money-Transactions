import { useEffect, useState } from "react";
import { useScenarioOptions, useScenarioRun, type ScenarioIn, type ScenarioOptions, type ScenarioOut } from "../api/client";
import { RectKey } from "../charts/common";
import { ACTION_COLORS } from "../charts/DecisionMap";
import { PairedBars } from "../charts/PairedBars";
import { Card, ErrorBox, Loading, Slider, StatTile } from "../components/ui";
import { fixed, int, money, moneyCompact, pct, prob } from "../format";
import { ACTION_NAMES, type Action } from "../policy";

type AttackId = ScenarioIn["attacks"] extends (infer T)[] | undefined ? T : never;

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  const key = JSON.stringify(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, ms]);
  return v;
}

export function ScenarioPage() {
  const opts = useScenarioOptions();
  if (opts.error) return <ErrorBox error={opts.error} />;
  if (!opts.data) return <Loading what="scenario options" />;
  return <ScenarioView o={opts.data} />;
}

/** Can't be dismissed: every number below it is simulated. */
function Banner({ text }: { text: string }) {
  return (
    <div className="synthetic-banner" role="note">
      <strong>Scenario mode.</strong> {text} Session and device rules need real device data in production.
    </div>
  );
}

function ScenarioView({ o }: { o: ScenarioOptions }) {
  const cur = o.currency_symbol;
  const m$ = (v: number) => money(v, cur);
  const [personaId, setPersonaId] = useState(o.personas[1]?.persona_id ?? o.personas[0]!.persona_id);
  const [attacks, setAttacks] = useState<AttackId[]>(o.attacks.map((a) => a.id));
  const [strength, setStrength] = useState(1);
  const [visibility, setVisibility] = useState(0);
  const [seed, setSeed] = useState(0);
  const body = useDebounced<ScenarioIn>({ persona_id: personaId, attacks, strength, attack_visibility: visibility, seed }, 150);
  const run = useScenarioRun(body);
  const persona = o.personas.find((p) => p.persona_id === personaId)!;
  const toggle = (id: AttackId) =>
    setAttacks((prev) => prev.includes(id) ? prev.filter((a) => a !== id) : o.attacks.map((a) => a.id).filter((a) => a === id || prev.includes(a)));

  return (
    <>
      <Banner text={o.banner} />
      <header className="page-head">
        <h1>Scenario</h1>
        <p>
          What could session and context signals add on top of the cost policy? Pick a persona and the attacks to
          simulate. Each transaction gets a base score borrowed from the real model, then the context signals
          (navigation before paying, unusual purpose, unusual amount, bursts) shift it. The cost policy decides
          twice, without and with that shift. Money in {o.currency}, with scenario-only cost settings.
        </p>
      </header>

      <div className="policy-layout">
        <aside className="card controls" aria-label="Scenario settings">
          <div className="controls-head"><h2>Scenario settings</h2></div>
          <div className="control-group">
            <label className="group-label" htmlFor="persona">Persona</label>
            <select id="persona" className="select" value={personaId} onChange={(e) => setPersonaId(e.target.value)}>
              {o.personas.map((p) => <option key={p.persona_id} value={p.persona_id}>{p.label}</option>)}
            </select>
            <dl className="persona-facts">
              <dt>Age</dt><dd>{persona.age_group}</dd>
              <dt>Platform</dt><dd>{persona.platform}</dd>
              <dt>Uses it</dt><dd>{persona.usage_frequency}</dd>
              <dt>Typical day</dt><dd>{int(persona.avg_daily_velocity)} payments, {m$(persona.avg_daily_spend)}</dd>
              <dt>Mostly for</dt><dd>{persona.primary_purposes.join(", ")}</dd>
            </dl>
          </div>

          <fieldset className="control-group">
            <legend className="group-label">Attacks to simulate (50 each)</legend>
            {o.attacks.map((a) => (
              <label key={a.id} className="check">
                <input type="checkbox" checked={attacks.includes(a.id)} onChange={() => toggle(a.id)} />
                <span><strong>{a.label}</strong><br /><span className="note">{a.description}</span></span>
              </label>
            ))}
          </fieldset>

          <div className="control-group">
            <div className="group-label">Assumptions</div>
            <Slider label="Context signal strength" value={strength} min={0} max={3} step={0.1}
                    format={(v) => `${fixed(v, 1)}×`} defaultValue={1} onChange={setStrength}
                    hint="0× turns the signals off; the weights at 1× are assumed, not fitted." />
            <Slider label="Attacks the base model can see" value={visibility} min={0} max={1} step={0.05}
                    format={(v) => pct(v, 0)} defaultValue={0} onChange={setVisibility}
                    hint="These attacks use the customer's own account, so by default the transaction looks genuine." />
            <button className="btn" onClick={() => setSeed(seed + 1)}>New random draw (now #{seed + 1})</button>
          </div>
        </aside>

        <div className="stack">
          {run.error ? <ErrorBox error={run.error} /> : !run.data ? <Loading what="the scenario" /> : (
            <ScenarioResults r={run.data} stale={run.isPlaceholderData || run.isFetching} m$={m$} />
          )}
        </div>
      </div>
    </>
  );
}

function arrow(a: string, b: string) {
  return `${a} → ${b}`;
}

function ScenarioResults({ r, stale, m$ }: { r: ScenarioOut; stale: boolean; m$: (v: number) => string }) {
  const w = r.without_context, c = r.with_context;
  const attacksRun = r.by_kind.filter((k) => k.kind !== "genuine");
  const genuine = r.by_kind.find((k) => k.kind === "genuine")!;
  return (
    <div className={`stack${stale ? " refetching" : ""}`}>
      <div className="grid grid-4">
        <StatTile label="Attack money stopped" value={attacksRun.length ? arrow(pct(w.fraud_pesos_stopped_share, 0), pct(c.fraud_pesos_stopped_share, 0)) : "–"}
                  detail={<>Without → with context signals · {m$(c.fraud_pesos_stopped)} of {m$(c.fraud_pesos_total)}</>} />
        <StatTile label="Genuine customers interrupted" value={arrow(int(w.genuine_stepped_up + w.genuine_blocked), int(c.genuine_stepped_up + c.genuine_blocked))}
                  detail={<>Of {int(genuine.n)} simulated genuine payments</>} />
        <StatTile label="Total cost" value={arrow(moneyCompact(w.total_cost, r.currency_symbol), moneyCompact(c.total_cost, r.currency_symbol))}
                  detail={<>{m$(w.total_cost)} → {m$(c.total_cost)} · fraud loss + friction + wrong blocks, simulated</>} />
        <StatTile label="Typical payment" value={m$(r.persona.typical_payment)}
                  detail={<>{r.persona.label} · daily spend ÷ daily payments</>} />
      </div>

      {attacksRun.length > 0 && (
        <Card title="Share of attack money stopped, by attack"
              subtitle="Blocked, plus step-ups weighted by the share of fraud step-up stops. Small attacks often stay approved: stepping up a small payment costs more than it saves."
              chart={<PairedBars aName="Without context signals" bName="With context signals" format={(v) => pct(v, 0)}
                                 rows={attacksRun.map((k) => ({ id: k.kind, label: k.label, a: k.stopped_share_without ?? 0,
                                                                b: k.stopped_share_with ?? 0, detail: `${k.n} attacks, ${m$(k.amount)}` }))} />}
              table={<KindTable r={r} />} />
      )}

      <Card title="What the signals look like"
            subtitle="Means per kind of transaction. Preamble: 0.1 for natural navigation up to 0.9 for a session with no events. Drift: how unusual the purpose is for this persona. Amount: 0 at or below the persona's mean, 1 at four standard deviations above."
            table={<SignalTable r={r} />} />

      <Card title="Sample of simulated transactions" subtitle="15 drawn at random, attacks first."
            table={<SampleTable r={r} />} />

      <Card title="Assumptions" table={<ul className="notes">{r.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>} />
    </div>
  );
}

function Decisions({ d }: { d: Record<string, number> }) {
  return <>{(["approve", "step_up", "block"] as Action[]).map((a) => `${int(d[a] ?? 0)} ${ACTION_NAMES[a].toLowerCase()}`).join(" · ")}</>;
}

function KindTable({ r }: { r: ScenarioOut }) {
  return (
    <table className="data">
      <thead><tr><th>Kind</th><th className="num">Count</th><th className="num">Stopped, without</th><th className="num">Stopped, with</th><th>Decisions without</th><th>Decisions with</th></tr></thead>
      <tbody>{r.by_kind.map((k) => (
        <tr key={k.kind}><td>{k.label}</td><td className="num">{int(k.n)}</td>
          <td className="num">{k.stopped_share_without == null ? "–" : pct(k.stopped_share_without, 0)}</td>
          <td className="num">{k.stopped_share_with == null ? "–" : pct(k.stopped_share_with, 0)}</td>
          <td><Decisions d={k.without} /></td><td><Decisions d={k.with} /></td></tr>
      ))}</tbody>
    </table>
  );
}

function SignalTable({ r }: { r: ScenarioOut }) {
  return (
    <table className="data">
      <thead><tr><th>Kind</th><th className="num">Preamble</th><th className="num">Purpose drift</th><th className="num">Amount</th>
        <th className="num">In bursts</th><th className="num">Mean P(fraud), base</th><th className="num">With signals</th></tr></thead>
      <tbody>{r.by_kind.map((k) => (
        <tr key={k.kind} className={k.kind === "genuine" ? "emph" : undefined}><td>{k.label}</td>
          <td className="num">{fixed(k.mean_preamble, 2)}</td><td className="num">{fixed(k.mean_drift, 2)}</td>
          <td className="num">{fixed(k.mean_amount_risk, 2)}</td><td className="num">{pct(k.burst_share, 0)}</td>
          <td className="num">{prob(k.mean_p_base)}</td><td className="num">{prob(k.mean_p_context)}</td></tr>
      ))}</tbody>
    </table>
  );
}

function SampleTable({ r }: { r: ScenarioOut }) {
  const label = (k: string) => r.by_kind.find((x) => x.kind === k)?.label ?? k;
  const d = (a: string) => <><RectKey color={ACTION_COLORS[a as Action]} /> {ACTION_NAMES[a as Action]}</>;
  return (
    <table className="data">
      <thead><tr><th>Kind</th><th className="num">Amount</th><th>Purpose</th><th className="num">App events</th>
        <th className="num">P(fraud) base</th><th className="num">With signals</th><th>Without</th><th>With</th></tr></thead>
      <tbody>{r.sample.slice(0, 15).map((s, i) => (
        <tr key={i}><td>{label(s.kind)}</td><td className="num">{money(s.amount, r.currency_symbol, 2)}</td>
          <td>{s.purpose.replace(/_/g, " ")}</td><td className="num">{s.session_events}{s.burst ? " · burst" : ""}</td>
          <td className="num">{prob(s.p_base)}</td><td className="num">{prob(s.p_context)}</td>
          <td>{d(s.decision_without)}</td><td>{d(s.decision_with)}</td></tr>
      ))}</tbody>
    </table>
  );
}
