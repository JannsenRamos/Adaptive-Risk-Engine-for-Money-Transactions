import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { CARRIED_KEYS } from "../useCosts";
import { useMeta } from "../api/client";

type Theme = "system" | "light" | "dark";

const PAGES: { to: string; label: string; phase?: number; simulated?: boolean }[] = [
  { to: "/results", label: "Results" },
  { to: "/policy", label: "Policy" },
  { to: "/decide", label: "Decide" },
  { to: "/replay", label: "Replay" },
  { to: "/scenario", label: "Scenario", simulated: true },
];

function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem("theme") as Theme) || "system");
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    localStorage.setItem("theme", theme);
  }, [theme]);
  const next = () => setTheme((t) => (t === "system" ? "light" : t === "light" ? "dark" : "system"));
  return [theme, next];
}

export function Layout() {
  const meta = useMeta();
  const [theme, nextTheme] = useTheme();
  // Cost settings follow the user between pages
  const { search } = useLocation();
  const carried = new URLSearchParams();
  const cur = new URLSearchParams(search);
  CARRIED_KEYS.forEach((k) => { const v = cur.get(k); if (v !== null) carried.set(k, v); });
  const carry = carried.toString() ? `?${carried}` : "";
  return (
    <div className="app">
      <nav className="nav" aria-label="Pages">
        <div className="nav-brand">SAVE</div>
        <div className="nav-sub">Approve, step-up or block</div>
        {PAGES.map((p) =>
          p.phase ? (
            <span key={p.to} className="nav-disabled" title={`Built in UI phase ${p.phase}`}>
              {p.label}<span className="nav-tag">soon</span>
            </span>
          ) : (
            <NavLink key={p.to} to={{ pathname: p.to, search: p.to === "/results" || p.simulated ? "" : carry }} className={({ isActive }) => (isActive ? "active" : undefined)}>
              {p.label}{p.simulated && <span className="nav-tag">simulated</span>}
            </NavLink>
          ),
        )}
        <div className="nav-foot">
          <button onClick={nextTheme} aria-label={`Theme: ${theme}. Change theme`}>Theme: {theme}</button>
          {meta.data && (
            <div>
              {meta.data.dataset}<br />model {meta.data.model_version}
            </div>
          )}
        </div>
      </nav>
      <main>
        <Outlet />
      </main>
    </div>
  );
}
