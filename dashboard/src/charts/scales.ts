// Minimal scales and tick generation for the SVG charts.

export type Scale = ((v: number) => number) & { domain: [number, number]; range: [number, number] };

export function linear(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  const f = ((v: number) => r0 + (v - d0) * k) as Scale;
  f.domain = domain;
  f.range = range;
  return f;
}

export function log(domain: [number, number], range: [number, number]): Scale {
  const l = linear([Math.log10(domain[0]), Math.log10(domain[1])], range);
  const f = ((v: number) => l(Math.log10(Math.max(v, domain[0])))) as Scale;
  f.domain = domain;
  f.range = range;
  return f;
}

function niceStep(raw: number): number {
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const err = raw / mag;
  const m = err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
  return m * mag;
}

/** Clean ticks inside [min, max]. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (max <= min) return [min];
  const step = niceStep((max - min) / count);
  const decimals = Math.max(0, -Math.floor(Math.log10(step)));
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) {
    out.push(Number(v.toFixed(decimals)));
  }
  return out;
}

/** Upper end rounded up to a clean tick, for a domain that starts at 0. */
export function niceMax(max: number, count = 5): number {
  if (max <= 0) return 1;
  const step = niceStep(max / count);
  return Math.ceil(max / step) * step;
}

/** Powers of ten covering [min, max]. */
export function logTicks(min: number, max: number): number[] {
  const out: number[] = [];
  for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) {
    out.push(Number(`1e${e}`));
  }
  return out;
}

export function logTickLabel(v: number): string {
  const e = Math.round(Math.log10(v));
  if (e >= -2 && e <= 0) return String(v);
  return `10${superscript(e)}`;
}

const SUP: Record<string, string> = {
  "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
  "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
};
function superscript(n: number): string {
  return String(n).split("").map((c) => SUP[c] ?? c).join("");
}

/** Index of the point whose x is nearest `x` (points sorted by x). */
export function nearestIndex(xs: number[], x: number): number {
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if ((xs[mid] as number) < x) lo = mid;
    else hi = mid;
  }
  const a = xs[lo] as number;
  const b = xs[hi] as number;
  return Math.abs(a - x) <= Math.abs(b - x) ? lo : hi;
}
