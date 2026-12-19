// Typed access to the FastAPI backend. Types come from schema.d.ts, which
// `npm run gen:api` generates from api/schemas.py.
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import type { components } from "./schema";

export type Schemas = components["schemas"];
export type Meta = Schemas["Meta"];
export type Results = Schemas["ResultsOut"];
export type Outcome = Schemas["Outcome"];
export type Period = Schemas["Period"];
export type Interval = Schemas["Interval"];
export type CostParamsIn = Schemas["CostParamsIn"];
export type PolicyEvaluate = Schemas["PolicyEvaluateOut"];
export type PolicyPoints = Schemas["PolicyPoints"];
export type ScoreOut = Schemas["ScoreOut"];
export type TxRow = Schemas["TxRow"];
export type TxPage = Schemas["TxPage"];
export type ReplayOut = Schemas["ReplayOut"];
// Scenario mode: simulated, used only by the Scenario page
export type ScenarioOptions = Schemas["ScenarioOptions"];
export type ScenarioIn = Schemas["ScenarioIn"];
export type ScenarioOut = Schemas["ScenarioOut"];
export type TxQuery = { offset: number; limit: number; only?: "fraud" | "genuine"; sort: "time" | "risk";
                        decision?: "approve" | "step_up" | "block" };

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  meta: () => request<Meta>("/api/meta"),
  results: () => request<Results>("/api/results"),
  evaluate: (body: { model: string; params: CostParamsIn; bootstrap: boolean }) =>
    request<PolicyEvaluate>("/api/policy/evaluate", { method: "POST", body: JSON.stringify(body) }),
  score: (row_id: number, params: CostParamsIn) =>
    request<ScoreOut>("/api/score", { method: "POST", body: JSON.stringify({ row_id, params }) }),
  transactions: (q: TxQuery) => {
    const u = new URLSearchParams({ offset: String(q.offset), limit: String(q.limit), sort: q.sort });
    if (q.only) u.set("only", q.only);
    if (q.decision) u.set("decision", q.decision);
    return request<TxPage>(`/api/transactions?${u}`);
  },
  replay: (body: { model: string; params: CostParamsIn; offset: number; limit: number }) =>
    request<ReplayOut>("/api/replay", { method: "POST", body: JSON.stringify(body) }),
  scenarioOptions: () => request<ScenarioOptions>("/api/scenario/options"),
  scenarioRun: (body: ScenarioIn) =>
    request<ScenarioOut>("/api/scenario/run", { method: "POST", body: JSON.stringify(body) }),
  points: (model: string) => request<PolicyPoints>(`/api/policy/points?model=${encodeURIComponent(model)}`),
};

export function useMeta() {
  return useQuery({ queryKey: ["meta"], queryFn: api.meta, staleTime: Infinity });
}

export function useResults() {
  return useQuery({ queryKey: ["results"], queryFn: api.results, staleTime: Infinity });
}

/** Policy outcomes on the test period. Keeps the last answer on screen while the next one loads. */
export function useEvaluate(model: string, params: CostParamsIn, bootstrap: boolean) {
  return useQuery({
    queryKey: ["evaluate", model, params, bootstrap],
    queryFn: () => api.evaluate({ model, params, bootstrap }),
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  });
}

export function usePoints(model: string) {
  return useQuery({ queryKey: ["points", model], queryFn: () => api.points(model), staleTime: Infinity });
}

export function useScore(rowId: number | null, params: CostParamsIn) {
  return useQuery({
    queryKey: ["score", rowId, params],
    queryFn: () => api.score(rowId!, params),
    enabled: rowId !== null,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  });
}

export function useTransactions(q: TxQuery) {
  return useQuery({ queryKey: ["transactions", q], queryFn: () => api.transactions(q),
                    placeholderData: keepPreviousData, staleTime: Infinity });
}

export function useScenarioOptions() {
  return useQuery({ queryKey: ["scenario-options"], queryFn: api.scenarioOptions, staleTime: Infinity });
}

export function useScenarioRun(body: ScenarioIn) {
  return useQuery({ queryKey: ["scenario-run", body], queryFn: () => api.scenarioRun(body),
                    placeholderData: keepPreviousData, staleTime: Infinity });
}
