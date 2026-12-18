// Typed access to the FastAPI backend. Types come from schema.d.ts, which
// `npm run gen:api` generates from api/schemas.py.
import { useQuery } from "@tanstack/react-query";
import type { components } from "./schema";

export type Schemas = components["schemas"];
export type Meta = Schemas["Meta"];
export type Results = Schemas["ResultsOut"];
export type Outcome = Schemas["Outcome"];
export type Period = Schemas["Period"];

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
};

export function useMeta() {
  return useQuery({ queryKey: ["meta"], queryFn: api.meta, staleTime: Infinity });
}

export function useResults() {
  return useQuery({ queryKey: ["results"], queryFn: api.results, staleTime: Infinity });
}
