// Cost settings and model choice, kept in the page address so they follow
// the user from Policy to Decide and Replay (and a link reopens them).
import { useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import type { Meta } from "./api/client";
import { COST_KEYS, costsFromSearch, type Costs } from "./policy";

export type Limits = Record<keyof Costs, [number, number]>;
export const STEP: Record<keyof Costs, number> = {
  liability: 0.05, stepup_friction: 0.25, stepup_catch_rate: 0.01,
  investigation_cost: 1, churn_prob: 0.01, clv: 10,
};
/** Query keys that carry between pages. */
export const CARRIED_KEYS = [...COST_KEYS, "model"] as const;

export function useCosts(meta: Meta) {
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
  const reset = () => setSearch((prev) => {
    const n = new URLSearchParams(prev);
    COST_KEYS.forEach((k) => n.delete(k));
    return n;
  }, { replace: true });
  const changedKeys = COST_KEYS.filter((k) => search.has(k));
  /** Query string with only the carried settings, for links to other pages. */
  const carry = (() => {
    const n = new URLSearchParams();
    CARRIED_KEYS.forEach((k) => { const v = search.get(k); if (v !== null) n.set(k, v); });
    const s = n.toString();
    return s ? `?${s}` : "";
  })();

  return { costs, defaults, limits, model, models, setCost, setModel, reset, changedKeys, carry, search, update };
}
