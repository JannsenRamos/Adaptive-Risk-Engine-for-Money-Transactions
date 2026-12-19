"""
scenario/simulate.py
────────────────────
Scenario mode: what session and context signals *could* add on top of the
cost policy. Everything here is simulated and never enters a reported metric.

How a run works
───────────────
1. Simulate one persona's genuine transactions (amount, purpose, the app
   events before paying) and, for each chosen attack type, some attacks.
2. Give each transaction a base P(fraud) by drawing from the real model's
   scores on genuine test rows. These attacks use the customer's own account
   or card, so a model that only sees the transaction has little to go on.
   `attack_visibility` hands a share of attacks a score drawn from real
   fraud rows instead.
3. Compute the context signals with scenario.context.ContextRetriever
   (preamble gate, purpose drift, amount z-score) plus a burst flag, and
   shift the score in log-odds by an assumed weight per signal. The shift is
   centred on the persona's own genuine behaviour, so an ordinary
   transaction keeps its base score.
4. Run the cost policy (policy.costs) twice, without and with the shift,
   and compare.

Money is in the personas' currency (₱) with its own cost settings: the
personas are Philippine e-wallet users, the real data is in euros, and the
two are never mixed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy.costs import ACTIONS, BLOCK, STEP_UP, CostParams, decide, outcomes
from scenario.context import ContextRetriever

PERSONAS_PATH = Path(__file__).resolve().parents[1] / "data" / "personas.json"
CURRENCY, CURRENCY_SYMBOL = "PHP", "₱"
BANNER = "Simulated data: not included in any reported metric."

# Peso cost settings for scenario mode (CostParams' own defaults)
SCENARIO_COSTS = CostParams()

# Assumed log-odds weight of each signal at strength 1. Not fitted to data.
SIGNAL_WEIGHTS = {"preamble": 3.0, "drift": 1.2, "amount": 1.5, "burst": 1.5}

PREAMBLE = ["check_balance", "view_history", "app_nav", "view_profile", "browse_offers", "open_menu"]
OTHER_PURPOSES = ["online_shopping", "crypto", "gaming", "remittance", "bills"]


@dataclass(frozen=True)
class AttackProfile:
    label: str
    description: str
    session: dict            # share of sessions: flash (no events) / none (events, no navigation) / partial / full
    purpose: str | None      # None: one of the persona's usual purposes
    amount_x: float          # median amount as a multiple of the persona's typical payment
    burst: float             # share sent in rapid bursts


ATTACKS: dict[str, AttackProfile] = {
    "session_hijack": AttackProfile(
        "Session hijack", "A stolen live session sends a P2P transfer straight away, with no navigation.",
        {"flash": 0.8, "none": 0.2}, "p2p_transfer", 3.0, 0.2),
    "cnp": AttackProfile(
        "Card-not-present", "Stolen card details used for an online purchase the persona doesn't usually make.",
        {"none": 0.5, "partial": 0.5}, "online_shopping", 1.5, 0.1),
    "cred_stuffing": AttackProfile(
        "Credential stuffing", "A bot replays leaked logins and sends small payments to stay under simple limits.",
        {"none": 1.0}, None, 0.5, 0.6),
    "account_drain": AttackProfile(
        "Account drain", "Once inside, the attacker fires off large transfers in quick succession.",
        {"flash": 0.5, "none": 0.5}, "p2p_transfer", 6.0, 1.0),
}
GENUINE_SESSION = {"full": 0.85, "partial": 0.11, "none": 0.03, "flash": 0.01}
GENUINE_BURST = 0.03


def load_personas() -> list[dict]:
    return json.loads(PERSONAS_PATH.read_text(encoding="utf-8"))


def _session(kind: str, rng: np.random.Generator) -> list[str]:
    if kind == "flash":
        return []
    if kind == "none":
        return ["login", "pay"]
    if kind == "partial":
        return [str(rng.choice(PREAMBLE)), "pay"]
    k = int(rng.integers(2, 5))
    return [*map(str, rng.choice(PREAMBLE, size=k, replace=False)), "pay"]


def _lognormal(rng, median: float, cv: float, n: int) -> np.ndarray:
    s = np.sqrt(np.log1p(cv ** 2))
    return np.round(median * np.exp(rng.normal(0, s, n)), 2)


def run_scenario(persona: dict, attacks: list[str], genuine_scores: np.ndarray, fraud_scores: np.ndarray, *,
                 n_genuine: int = 2000, attacks_per_type: int = 50, strength: float = 1.0,
                 attack_visibility: float = 0.0, params: CostParams = SCENARIO_COSTS, seed: int = 0) -> dict:
    unknown = [a for a in attacks if a not in ATTACKS]
    if unknown:
        raise ValueError(f"unknown attack types: {unknown}")
    rng = np.random.default_rng(seed)
    ctx = ContextRetriever(persona)
    traits = persona["behavioral_traits"]
    weights = traits["purpose_weights"]
    mu = float(traits.get("avg_daily_spend", 500)) / max(int(traits.get("avg_daily_velocity", 3)), 1)
    cap = float(persona.get("starting_balance", 50 * mu))

    kinds, amounts, purposes, sessions, bursts = [], [], [], [], []

    # Genuine: usual purposes (by affinity), mostly natural navigation
    p_w = np.array(list(weights.values()), float)
    p_w = p_w / p_w.sum()
    for i, amt in enumerate(_lognormal(rng, mu, 0.6, n_genuine)):
        kinds.append("genuine")
        amounts.append(min(float(amt), cap))
        purposes.append(str(rng.choice(list(weights), p=p_w)) if rng.random() < 0.95 else str(rng.choice(OTHER_PURPOSES)))
        sessions.append(_session(str(rng.choice(list(GENUINE_SESSION), p=list(GENUINE_SESSION.values()))), rng))
        bursts.append(bool(rng.random() < GENUINE_BURST))

    for name in attacks:
        prof = ATTACKS[name]
        s_kinds, s_p = list(prof.session), list(prof.session.values())
        for amt in _lognormal(rng, prof.amount_x * mu, 0.5, attacks_per_type):
            kinds.append(name)
            amounts.append(min(float(amt), cap))
            purposes.append(prof.purpose or str(rng.choice(list(weights), p=p_w)))
            sessions.append(_session(str(rng.choice(s_kinds, p=s_p)), rng))
            bursts.append(bool(rng.random() < prof.burst))

    kinds_a = np.array(kinds)
    is_attack = kinds_a != "genuine"
    a = np.array(amounts)
    n = len(a)

    # Base scores borrowed from the real model's score distribution
    p_base = rng.choice(genuine_scores, size=n)
    visible = is_attack & (rng.random(n) < attack_visibility)
    p_base[visible] = rng.choice(fraud_scores, size=int(visible.sum()))

    sig = [ctx.evaluate(purposes[i], sessions[i], a[i]) for i in range(n)]
    preamble = np.array([s.preamble.score for s in sig])
    drift = np.array([s.drift for s in sig])
    amount_risk = np.array([s.amount.risk for s in sig])
    burst = np.array(bursts, float)
    raw = (SIGNAL_WEIGHTS["preamble"] * preamble + SIGNAL_WEIGHTS["drift"] * drift
           + SIGNAL_WEIGHTS["amount"] * amount_risk + SIGNAL_WEIGHTS["burst"] * burst)
    shift = strength * (raw - raw[~is_attack].mean())       # centred on genuine behaviour
    logit = np.log(np.clip(p_base, 1e-9, 1 - 1e-9) / (1 - np.clip(p_base, 1e-9, 1 - 1e-9)))
    p_ctx = 1 / (1 + np.exp(-(logit + shift)))

    act_base = decide(p_base, a, params)
    act_ctx = decide(p_ctx, a, params)
    y = is_attack.astype(int)

    def stopped_share(act, m):
        tot = a[m].sum()
        got = a[m & (act == BLOCK)].sum() + params.stepup_catch_rate * a[m & (act == STEP_UP)].sum()
        return float(got / tot) if tot > 0 else 0.0

    by_kind = []
    for k in ["genuine", *attacks]:
        m = kinds_a == k
        by_kind.append({
            "kind": k, "label": "Genuine" if k == "genuine" else ATTACKS[k].label,
            "n": int(m.sum()), "amount": float(a[m].sum()),
            "mean_preamble": float(preamble[m].mean()), "mean_drift": float(drift[m].mean()),
            "mean_amount_risk": float(amount_risk[m].mean()), "burst_share": float(burst[m].mean()),
            "mean_p_base": float(p_base[m].mean()), "mean_p_context": float(p_ctx[m].mean()),
            "without": {act: int((act_base[m] == i).sum()) for i, act in enumerate(ACTIONS)},
            "with": {act: int((act_ctx[m] == i).sum()) for i, act in enumerate(ACTIONS)},
            "stopped_share_without": stopped_share(act_base, m) if k != "genuine" else None,
            "stopped_share_with": stopped_share(act_ctx, m) if k != "genuine" else None,
        })

    sample = rng.permutation(n)[:40]
    sample = sample[np.argsort(~is_attack[sample], kind="stable")]
    return {
        "synthetic": True,
        "banner": BANNER,
        "currency": CURRENCY, "currency_symbol": CURRENCY_SYMBOL,
        "persona": {"persona_id": persona["persona_id"], "label": persona["label"],
                    "typical_payment": round(mu, 2), "starting_balance": cap},
        "settings": {"attacks": attacks, "n_genuine": n_genuine, "attacks_per_type": attacks_per_type,
                     "strength": strength, "attack_visibility": attack_visibility, "seed": seed},
        "params": params.to_dict(),
        "signal_weights": SIGNAL_WEIGHTS,
        "without_context": outcomes(y, act_base, a, params),
        "with_context": outcomes(y, act_ctx, a, params),
        "by_kind": by_kind,
        "sample": [{
            "kind": str(kinds_a[i]), "amount": float(a[i]), "purpose": purposes[i],
            "session_events": len(sessions[i]), "preamble": float(preamble[i]), "drift": float(drift[i]),
            "amount_risk": float(amount_risk[i]), "burst": bool(burst[i]),
            "p_base": float(p_base[i]), "p_context": float(p_ctx[i]),
            "decision_without": ACTIONS[int(act_base[i])], "decision_with": ACTIONS[int(act_ctx[i])],
        } for i in sample],
        "assumptions": [
            "Every transaction here is simulated from the persona file; none is real.",
            "Base scores are drawn from the credit-card model's scores on real genuine test rows "
            f"({pct(attack_visibility)} of attacks get a score from real fraud rows instead).",
            f"Signal weights in log-odds at strength 1: preamble {SIGNAL_WEIGHTS['preamble']}, purpose drift "
            f"{SIGNAL_WEIGHTS['drift']}, amount {SIGNAL_WEIGHTS['amount']}, burst {SIGNAL_WEIGHTS['burst']}. "
            "They are assumptions, not fitted to data.",
            "Session and device signals need real device data in production; this dataset has none.",
            "Costs are in pesos with scenario-only settings, separate from the euro settings used on the real data.",
        ],
    }


def pct(v: float) -> str:
    return f"{v * 100:.0f}%"
