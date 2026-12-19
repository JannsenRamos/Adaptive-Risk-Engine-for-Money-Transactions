// Number formatting. Money always uses the dataset's own currency symbol
// (from /api/meta), never a hard-coded one.

const nf = (opts: Intl.NumberFormatOptions) => new Intl.NumberFormat("en-US", opts);

export function money(v: number, symbol: string, digits = 0): string {
  const sign = v < 0 ? "−" : "";
  return `${sign}${symbol}${nf({ minimumFractionDigits: digits, maximumFractionDigits: digits }).format(Math.abs(v))}`;
}

/** Compact for axis ticks: €0, €500, €1K, €12K, €1.2M */
export function moneyCompact(v: number, symbol: string): string {
  const sign = v < 0 ? "−" : "";
  return `${sign}${symbol}${nf({ notation: "compact", maximumFractionDigits: 1 }).format(Math.abs(v))}`;
}

export function int(v: number): string {
  return nf({ maximumFractionDigits: 0 }).format(v);
}

export function fixed(v: number, digits = 2): string {
  return nf({ minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v);
}

/** Share as a percentage; small shares keep significant digits (0.124%). */
export function pct(v: number, digits?: number): string {
  const p = v * 100;
  const d = digits ?? (p !== 0 && Math.abs(p) < 1 ? 3 : 1);
  return `${nf({ minimumFractionDigits: d, maximumFractionDigits: d }).format(p)}%`;
}

/** Probabilities spanning many orders of magnitude: 0.0126, 0.00034, 1.8e-5 */
export function prob(v: number): string {
  if (v === 0) return "0";
  if (v >= 0.01) return fixed(v, 3);
  if (v >= 0.0001) return v.toPrecision(2);
  return v.toExponential(1);
}

export function range(lo: number, hi: number, f: (v: number) => string): string {
  return `${f(lo)} to ${f(hi)}`;
}

export const MODEL_NAMES: Record<string, string> = {
  lgbm: "LightGBM",
  logreg: "Logistic regression",
  lgbm_mule: "LightGBM + mule-pair feature",
  lgbm_no_balance_errors: "LightGBM without balance errors",
};

export const POLICY_NAMES: Record<string, string> = {
  cost_policy: "Cost policy",
  fixed_two_thresholds: "Best fixed two-threshold rule",
  fixed_threshold: "Best fixed threshold",
  rule_block: "Rule: block flagged",
  approve_all: "Approve everything",
};

export const PERIOD_NAMES: Record<string, string> = {
  train: "Training",
  cal: "Calibration and threshold tuning",
  test: "Test (held out)",
};

/** Hours since the first transaction → "Day 2 · 12:05". */
export function clock(hours: number): string {
  const totalMin = Math.floor(hours * 60 + 1e-6);
  const day = Math.floor(totalMin / (24 * 60)) + 1;
  const h = Math.floor((totalMin % (24 * 60)) / 60);
  const m = totalMin % 60;
  return `Day ${day} · ${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}
