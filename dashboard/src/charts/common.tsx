import { useLayoutEffect, useRef, useState, type ReactNode } from "react";

/** Width of a container, kept current with a ResizeObserver. */
export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    const ro = new ResizeObserver(([entry]) => {
      if (entry) setWidth(entry.contentRect.width);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

export type TooltipRow = { key: ReactNode; value: string; name: string };

/** Values lead, names follow; keyed by a short mark of the series color. */
export function Tooltip({ x, y, width, title, rows }: {
  x: number; y: number; width: number; title: string; rows: TooltipRow[];
}) {
  // Keep inside the chart: flip to the left of the pointer near the right edge
  const left = x > width - 190 ? Math.max(0, x - 180) : x + 14;
  return (
    <div className="tooltip" style={{ left, top: Math.max(0, y - 10) }} role="status">
      <div className="tt-title">{title}</div>
      {rows.map((r, i) => (
        <div className="tt-row" key={i}>
          {r.key}
          <strong>{r.value}</strong>
          <span className="name">{r.name}</span>
        </div>
      ))}
    </div>
  );
}

export const LineKey = ({ color }: { color: string }) => (
  <span className="key-line" style={{ background: color }} />
);
export const DotKey = ({ color, hollow }: { color: string; hollow?: boolean }) => (
  <span className={`key-dot${hollow ? " hollow" : ""}`} style={hollow ? undefined : { background: color }} />
);
export const RectKey = ({ color }: { color: string }) => (
  <span className="key-rect" style={{ background: color }} />
);
export const DashKey = () => <span className="key-dash" />;

export function Legend({ items }: { items: { key: ReactNode; name: string }[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.name}>{it.key}{it.name}</span>
      ))}
    </div>
  );
}
