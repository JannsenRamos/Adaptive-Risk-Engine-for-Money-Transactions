import { useId, useState, type ReactNode } from "react";

/** A card whose chart always has a table view one click away. */
export function Card({ title, subtitle, chart, table, actions }: {
  title: string; subtitle?: ReactNode; chart?: ReactNode; table?: ReactNode; actions?: ReactNode;
}) {
  const [view, setView] = useState<"chart" | "table">(chart ? "chart" : "table");
  return (
    <section className="card" aria-label={title}>
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
        <div className="card-actions">
          {actions}
          {chart && table && (
            <div className="toggle" role="group" aria-label="View">
              <button aria-pressed={view === "chart"} onClick={() => setView("chart")}>Chart</button>
              <button aria-pressed={view === "table"} onClick={() => setView("table")}>Table</button>
            </div>
          )}
        </div>
      </div>
      {view === "chart" ? chart : table}
    </section>
  );
}

export function Toggle<T extends string>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div className="toggle" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} aria-pressed={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function StatTile({ label, value, detail }: { label: string; value: string; detail?: ReactNode }) {
  return (
    <div className="card tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {detail && <div className="detail">{detail}</div>}
    </div>
  );
}

export function Loading({ what }: { what: string }) {
  return <p className="note">Loading {what}…</p>;
}

export function ErrorBox({ error }: { error: unknown }) {
  const msg = error instanceof Error ? error.message : String(error);
  return (
    <div className="card error" role="alert">
      <strong>Couldn't reach the API.</strong>
      <p className="note">{msg}</p>
      <p className="note">Start it with <code>python -m api</code> from the repo root, and build the
        artifacts first if needed: <code>python -m scoring.build_artifacts</code>.</p>
    </div>
  );
}

/** A labelled range input that shows its value and, when moved, the default. */
export function Slider({ label, value, min, max, step, onChange, format, hint, defaultValue }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format: (v: number) => string; hint?: ReactNode; defaultValue?: number;
}) {
  const id = useId();
  const moved = defaultValue !== undefined && Math.abs(value - defaultValue) > step / 2;
  return (
    <div className="slider">
      <div className="slider-head">
        <label htmlFor={id}>{label}</label>
        <output htmlFor={id}>{format(value)}</output>
      </div>
      <input id={id} type="range" min={min} max={max} step={step} value={value}
             aria-valuetext={format(value)} onChange={(e) => onChange(Number(e.target.value))} />
      <div className="slider-hint">
        {hint}
        {moved && <> <button className="link" onClick={() => onChange(defaultValue!)}>default {format(defaultValue!)}</button></>}
      </div>
    </div>
  );
}
