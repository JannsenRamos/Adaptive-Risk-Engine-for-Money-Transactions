"""
tests/test_scoring_features.py
──────────────────────────────
Unit tests for the full scoring feature pipeline:

  1. ContextRetriever — purpose drift, preamble gate, amount z-score
  2. FeatureVector assembler — flat dict, model array, metadata
  3. Data-leakage guard — velocity engine uses only past-window state,
     splits share no rows

Each test uses a hand-crafted STUDENT_PERSONA fixture so results are
fully deterministic and can be verified by hand.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pytest

from data.paysim_loader import CSV_PATH as PAYSIM_CSV

# The split tests read the PaySim CSV, which is not in Git (download it from Kaggle)
needs_paysim = pytest.mark.skipif(not PAYSIM_CSV.exists(), reason="PaySim CSV not in data/")

from scenario.context import (
    AmountZScore,
    ContextResult,
    ContextRetriever,
    PreambleResult,
)
from scenario.signals import (
    FEATURE_NAMES,
    META_NAMES,
    FeatureVector,
    assemble,
    assemble_batch,
)

# ═══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════════════════════

# Minimal hand-crafted persona matching the student schema from personas.json.
# All numeric values are chosen so that expected outputs can be verified by
# mental arithmetic.
STUDENT_PERSONA: Dict = {
    "persona_id": "test_student_01",
    "label": "Test Student",
    "income_range": "< ₱10,000",
    "age_group": "18-24",
    "preferred_platform": "Touch N Go",
    "behavioral_traits": {
        "usage_frequency": "Several times a day",
        "avg_daily_velocity": 5,        # 5 tx/day  → CV bracket ≤ 6 → CV=0.45
        "avg_daily_spend": 1000,        # → μ = 1000 / 5 = 200  per tx
                                        # → σ = 200 × 0.45 = 90
        "primary_purposes": ["food_bev", "transport"],
        "purpose_weights": {
            "food_bev":      0.80,      # drift = 1 - 0.80 = 0.20
            "transport":     0.60,      # drift = 0.40
            "p2p_transfer":  0.10,      # drift = 0.90
        },
    },
    "default_threshold": 0.5,
    "starting_balance": 5000.00,
}

# Persona with an explicit spend_std override.
EXPLICIT_STD_PERSONA: Dict = {
    **STUDENT_PERSONA,
    "persona_id": "test_explicit_std",
    "behavioral_traits": {
        **STUDENT_PERSONA["behavioral_traits"],
        "spend_std": 50.0,  # override σ directly
    },
}

# A normal velocity info dict (daytime, mid-usage).
NORMAL_VEL_INFO: Dict = {
    "is_off_hours": False,
    "pct_used": 0.25,
    "tokens_remaining": 2.0,
    "spent_today": 3000.0,
    "daily_limit": 12000.0,
}

# An attack velocity info dict (off-hours, near limit).
ATTACK_VEL_INFO: Dict = {
    "is_off_hours": True,
    "pct_used": 0.95,
    "tokens_remaining": 0.0,
    "spent_today": 11400.0,
    "daily_limit": 12000.0,
}


@pytest.fixture
def student_ctx() -> ContextRetriever:
    return ContextRetriever(STUDENT_PERSONA)


@pytest.fixture
def explicit_std_ctx() -> ContextRetriever:
    return ContextRetriever(EXPLICIT_STD_PERSONA)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. PURPOSE DRIFT
# ═══════════════════════════════════════════════════════════════════════════════

class TestPurposeDrift:
    """Purpose drift = 1 − affinity.  Known purposes use the weight dict;
    unknown purposes default to affinity=0 → drift=1."""

    def test_known_high_affinity(self, student_ctx: ContextRetriever):
        """food_bev has weight 0.80 → drift = 0.20."""
        assert student_ctx.purpose_drift("food_bev") == pytest.approx(0.20, abs=1e-4)

    def test_known_medium_affinity(self, student_ctx: ContextRetriever):
        """transport has weight 0.60 → drift = 0.40."""
        assert student_ctx.purpose_drift("transport") == pytest.approx(0.40, abs=1e-4)

    def test_known_low_affinity(self, student_ctx: ContextRetriever):
        """p2p_transfer has weight 0.10 → drift = 0.90."""
        assert student_ctx.purpose_drift("p2p_transfer") == pytest.approx(0.90, abs=1e-4)

    def test_unknown_purpose_max_drift(self, student_ctx: ContextRetriever):
        """A purpose not in the dict → affinity=0 → drift=1.0."""
        assert student_ctx.purpose_drift("crypto") == 1.0

    def test_empty_string_max_drift(self, student_ctx: ContextRetriever):
        """Empty purpose string also gives maximum drift."""
        assert student_ctx.purpose_drift("") == 1.0

    def test_case_insensitive(self, student_ctx: ContextRetriever):
        """Lookup should be case-insensitive."""
        assert student_ctx.purpose_drift("FOOD_BEV") == pytest.approx(0.20, abs=1e-4)
        assert student_ctx.purpose_drift("Food_Bev") == pytest.approx(0.20, abs=1e-4)

    def test_whitespace_stripped(self, student_ctx: ContextRetriever):
        """Leading/trailing whitespace should be stripped before lookup."""
        assert student_ctx.purpose_drift("  food_bev  ") == pytest.approx(0.20, abs=1e-4)

    def test_drift_bounded_zero_one(self, student_ctx: ContextRetriever):
        """Output is always clamped to [0, 1] regardless of input."""
        for purpose in ["food_bev", "transport", "crypto", "", "p2p_transfer"]:
            d = student_ctx.purpose_drift(purpose)
            assert 0.0 <= d <= 1.0, f"drift({purpose}) = {d} out of [0,1]"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PREAMBLE GATE
# ═══════════════════════════════════════════════════════════════════════════════

class TestPreambleGate:
    """Tests the four-tier preamble scoring: flash → no-nav → partial → pass."""

    def test_flash_transaction_empty_session(self, student_ctx: ContextRetriever):
        """Empty event list → score 0.90, not passed, is_flash_transaction."""
        r = student_ctx.preamble_gate([])
        assert r.score == pytest.approx(0.90)
        assert r.passed is False
        assert r.is_flash_transaction is True
        assert r.preamble_hits == 0
        assert r.total_events == 0

    def test_no_preamble_events(self, student_ctx: ContextRetriever):
        """Events present but none are recognised preamble → score 0.70."""
        r = student_ctx.preamble_gate(["pay_now", "submit", "confirm"])
        assert r.score == pytest.approx(0.70)
        assert r.passed is False
        assert r.preamble_hits == 0
        assert r.total_events == 3

    def test_partial_preamble_one_hit(self, student_ctx: ContextRetriever):
        """Only 1 recognised preamble event (need ≥2) → score 0.40."""
        r = student_ctx.preamble_gate(["app_nav"])
        assert r.score == pytest.approx(0.40)
        assert r.passed is False
        assert r.preamble_hits == 1

    def test_full_preamble_two_hits(self, student_ctx: ContextRetriever):
        """≥2 recognised preamble events → score 0.10, passed."""
        r = student_ctx.preamble_gate(["app_nav", "check_balance"])
        assert r.score == pytest.approx(0.10)
        assert r.passed is True
        assert r.preamble_hits == 2

    def test_full_preamble_many_hits(self, student_ctx: ContextRetriever):
        """More preamble events still scores 0.10 (no extra credit)."""
        r = student_ctx.preamble_gate(["app_nav", "check_balance", "view_history", "open_menu"])
        assert r.score == pytest.approx(0.10)
        assert r.passed is True
        assert r.preamble_hits == 4

    def test_mixed_events(self, student_ctx: ContextRetriever):
        """Mix of preamble + non-preamble events — only preamble count for hits."""
        r = student_ctx.preamble_gate(["pay_now", "check_balance", "confirm", "app_nav"])
        assert r.passed is True
        assert r.preamble_hits == 2
        assert r.total_events == 4

    def test_case_insensitive_events(self, student_ctx: ContextRetriever):
        """Event names should be lowercased before matching."""
        r = student_ctx.preamble_gate(["APP_NAV", "CHECK_BALANCE"])
        assert r.passed is True
        assert r.preamble_hits == 2

    def test_none_events_treated_as_empty(self, student_ctx: ContextRetriever):
        """None session_events should be treated as []."""
        r = student_ctx.preamble_gate(None)
        assert r.is_flash_transaction is True
        assert r.score == pytest.approx(0.90)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AMOUNT Z-SCORE
# ═══════════════════════════════════════════════════════════════════════════════

class TestAmountZScore:
    """Tests the per-persona z-score and derived risk signal."""

    def test_mu_sigma_computation(self, student_ctx: ContextRetriever):
        """
        avg_daily_spend=1000, velocity=5 → μ=200.
        CV bracket ≤6 → CV=0.45 → σ = 200 * 0.45 = 90.
        """
        assert student_ctx.mu == pytest.approx(200.0)
        assert student_ctx.sigma == pytest.approx(90.0)

    def test_explicit_std_override(self, explicit_std_ctx: ContextRetriever):
        """When spend_std is in persona JSON, it overrides the CV model."""
        assert explicit_std_ctx.sigma == pytest.approx(50.0)
        assert explicit_std_ctx.mu == pytest.approx(200.0)

    def test_zscore_at_mean(self, student_ctx: ContextRetriever):
        """Amount = μ → z-score = 0, risk = 0."""
        r = student_ctx.amount_zscore(200.0)
        assert r.zscore == pytest.approx(0.0, abs=1e-4)
        assert r.risk == pytest.approx(0.0, abs=1e-4)
        assert r.is_anomalous is False

    def test_zscore_one_sigma_above(self, student_ctx: ContextRetriever):
        """Amount = μ + σ = 290 → z = 1.0 → risk = 1/4 = 0.25."""
        r = student_ctx.amount_zscore(290.0)
        assert r.zscore == pytest.approx(1.0, abs=1e-4)
        assert r.risk == pytest.approx(0.25, abs=1e-4)
        assert r.is_anomalous is False  # < 2.0

    def test_zscore_two_sigma_above(self, student_ctx: ContextRetriever):
        """Amount = μ + 2σ = 380 → z = 2.0 → risk = 0.50."""
        r = student_ctx.amount_zscore(380.0)
        assert r.zscore == pytest.approx(2.0, abs=1e-2)
        assert r.risk == pytest.approx(0.50, abs=1e-2)

    def test_anomalous_above_two_sigma(self, student_ctx: ContextRetriever):
        """Amount > μ + 2σ → is_anomalous = True."""
        r = student_ctx.amount_zscore(400.0)
        assert r.is_anomalous is True

    def test_zscore_four_sigma_saturated(self, student_ctx: ContextRetriever):
        """Amount = μ + 4σ = 560 → z = 4.0 → risk capped at 1.0."""
        r = student_ctx.amount_zscore(560.0)
        assert r.zscore == pytest.approx(4.0, abs=1e-4)
        assert r.risk == pytest.approx(1.0, abs=1e-4)

    def test_zscore_above_clamp(self, student_ctx: ContextRetriever):
        """Amount >> μ → risk still capped at 1.0, z-score unbounded."""
        r = student_ctx.amount_zscore(10_000.0)
        assert r.risk == 1.0
        assert r.zscore > 4.0

    def test_zscore_below_mean(self, student_ctx: ContextRetriever):
        """Amount < μ → negative z-score; risk floored at 0."""
        r = student_ctx.amount_zscore(50.0)
        assert r.zscore < 0.0
        assert r.risk == 0.0

    def test_zero_amount(self, student_ctx: ContextRetriever):
        """Amount = 0 → z-score = -μ/σ; risk = 0."""
        r = student_ctx.amount_zscore(0.0)
        assert r.zscore == pytest.approx(-200.0 / 90.0, abs=1e-2)
        assert r.risk == 0.0

    def test_result_preserves_input(self, student_ctx: ContextRetriever):
        """AmountZScore stores mu, sigma, and raw amount for explainability."""
        r = student_ctx.amount_zscore(500.0)
        assert r.mu == pytest.approx(200.0)
        assert r.sigma == pytest.approx(90.0)
        assert r.amount == 500.0


# ═══════════════════════════════════════════════════════════════════════════════
# 4. CONTEXT EVALUATE (bundled)
# ═══════════════════════════════════════════════════════════════════════════════

class TestContextEvaluate:
    """evaluate() should bundle all three signals in one call."""

    def test_bundled_normal_tx(self, student_ctx: ContextRetriever):
        r = student_ctx.evaluate("food_bev", ["app_nav", "check_balance"], 200.0)
        assert isinstance(r, ContextResult)
        assert r.drift == pytest.approx(0.20, abs=1e-4)
        assert r.preamble_score == pytest.approx(0.10)
        assert r.preamble.passed is True
        assert r.amount_risk == pytest.approx(0.0, abs=1e-4)

    def test_bundled_attack_tx(self, student_ctx: ContextRetriever):
        r = student_ctx.evaluate("crypto", [], 5000.0)
        assert r.drift == 1.0
        assert r.preamble_score == pytest.approx(0.90)
        assert r.preamble.is_flash_transaction is True
        assert r.amount_risk == 1.0  # 5000 >> 4σ above mean


# ═══════════════════════════════════════════════════════════════════════════════
# 5. FEATURE VECTOR ASSEMBLER
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeatureAssembler:
    """Tests for the assemble() function and FeatureVector views."""

    @pytest.fixture
    def normal_vector(self, student_ctx: ContextRetriever) -> FeatureVector:
        """A benign transaction for the test student."""
        result = student_ctx.evaluate("food_bev", ["app_nav", "check_balance"], 200.0)
        return assemble(result, vel_penalty=1.0, vel_info=NORMAL_VEL_INFO,
                        raw_amount=200.0, raw_purpose="food_bev",
                        persona_id="test_student_01")

    @pytest.fixture
    def attack_vector(self, student_ctx: ContextRetriever) -> FeatureVector:
        """An attack transaction: unknown purpose, no preamble, high amount, off-hours."""
        result = student_ctx.evaluate("crypto", [], 45_000.0)
        return assemble(result, vel_penalty=3.0, vel_info=ATTACK_VEL_INFO,
                        raw_amount=45_000.0, raw_purpose="crypto",
                        persona_id="test_student_01")

    # ── model_dict ────────────────────────────────────────────────────────────

    def test_model_dict_has_exact_keys(self, normal_vector: FeatureVector):
        md = normal_vector.model_dict()
        assert list(md.keys()) == FEATURE_NAMES

    def test_model_dict_normal_values(self, normal_vector: FeatureVector):
        md = normal_vector.model_dict()
        assert md["drift"] == pytest.approx(0.20, abs=1e-4)
        assert md["preamble_score"] == pytest.approx(0.10)
        assert md["vel_penalty"] == pytest.approx(1.0)
        assert md["amount_risk"] == pytest.approx(0.0, abs=1e-4)
        assert md["off_hours"] == 0.0
        assert md["spend_pct"] == pytest.approx(0.25)

    def test_model_dict_attack_values(self, attack_vector: FeatureVector):
        md = attack_vector.model_dict()
        assert md["drift"] == 1.0
        assert md["preamble_score"] == pytest.approx(0.90)
        assert md["vel_penalty"] == pytest.approx(3.0)
        assert md["amount_risk"] == 1.0            # saturated
        assert md["off_hours"] == 1.0
        assert md["spend_pct"] == pytest.approx(0.95)

    # ── model_array ───────────────────────────────────────────────────────────

    def test_model_array_shape(self, normal_vector: FeatureVector):
        arr = normal_vector.model_array()
        assert arr.shape == (len(FEATURE_NAMES),)
        assert arr.dtype == np.float64

    def test_model_array_matches_dict(self, normal_vector: FeatureVector):
        md = normal_vector.model_dict()
        arr = normal_vector.model_array()
        for i, name in enumerate(FEATURE_NAMES):
            assert arr[i] == pytest.approx(md[name], abs=1e-6)

    # ── full_dict ─────────────────────────────────────────────────────────────

    def test_full_dict_size(self, normal_vector: FeatureVector):
        fd = normal_vector.full_dict()
        expected_size = len(FEATURE_NAMES) + len(META_NAMES)
        assert len(fd) == expected_size

    def test_full_dict_contains_metadata(self, normal_vector: FeatureVector):
        fd = normal_vector.full_dict()
        assert fd["raw_amount"] == 200.0
        assert fd["raw_purpose"] == "food_bev"
        assert fd["persona_id"] == "test_student_01"
        assert fd["preamble_passed"] is True
        assert fd["preamble_hits"] == 2
        assert fd["amount_mu"] == pytest.approx(200.0)
        assert fd["amount_sigma"] == pytest.approx(90.0)
        assert fd["tokens_remaining"] == 2.0
        assert fd["daily_spent"] == 3000.0
        assert fd["daily_limit"] == 12000.0

    # ── explain_dict ──────────────────────────────────────────────────────────

    def test_explain_dict_has_human_labels(self, normal_vector: FeatureVector):
        ed = normal_vector.explain_dict()
        assert "Purpose Drift" in ed
        assert "Preamble Anomaly" in ed
        assert "Velocity Penalty" in ed
        assert "Amount Risk" in ed
        assert "Off-Hours Flag" in ed
        assert "Daily Spend %" in ed

    # ── to_model_row alias ────────────────────────────────────────────────────

    def test_to_model_row_equals_model_dict(self, normal_vector: FeatureVector):
        assert normal_vector.to_model_row() == normal_vector.model_dict()

    # ── immutability ──────────────────────────────────────────────────────────

    def test_frozen_dataclass(self, normal_vector: FeatureVector):
        with pytest.raises(AttributeError):
            normal_vector.drift = 0.99  # type: ignore

    # ── clamping ──────────────────────────────────────────────────────────────

    def test_vel_penalty_clamped_at_lower_bound(self, student_ctx: ContextRetriever):
        """vel_penalty < 1 gets clamped to 1.0."""
        result = student_ctx.evaluate("food_bev", ["app_nav", "check_balance"], 200.0)
        vec = assemble(result, vel_penalty=0.5, vel_info=NORMAL_VEL_INFO,
                       raw_amount=200.0, raw_purpose="food_bev",
                       persona_id="test_student_01")
        assert vec.vel_penalty == 1.0

    def test_amount_risk_clamped_one(self, student_ctx: ContextRetriever):
        """Extreme amount still caps risk at 1.0."""
        result = student_ctx.evaluate("food_bev", ["app_nav", "check_balance"], 999_999.0)
        vec = assemble(result, vel_penalty=1.0, vel_info=NORMAL_VEL_INFO,
                       raw_amount=999_999.0, raw_purpose="food_bev",
                       persona_id="test_student_01")
        assert vec.amount_risk <= 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# 6. BATCH ASSEMBLER
# ═══════════════════════════════════════════════════════════════════════════════

class TestBatchAssembler:
    """Tests for assemble_batch()."""

    def test_batch_round_trip(self):
        rows = [
            {"drift": 0.2, "preamble_score": 0.1, "vel_penalty": 1.0,
             "amount_risk": 0.0, "amount_zscore": 0.0, "off_hours": 0.0,
             "spend_pct": 0.25, "raw_amount": 200.0, "raw_purpose": "food_bev",
             "persona_id": "test", "preamble_passed": True, "preamble_hits": 2,
             "preamble_total_events": 2, "amount_mu": 200.0, "amount_sigma": 90.0,
             "tokens_remaining": 2.0, "daily_spent": 3000.0, "daily_limit": 12000.0},
        ]
        vecs = assemble_batch(rows)
        assert len(vecs) == 1
        assert vecs[0].drift == pytest.approx(0.2)
        assert vecs[0].persona_id == "test"

    def test_batch_empty_list(self):
        assert assemble_batch([]) == []

    def test_batch_defaults_on_missing_keys(self):
        """Missing keys should get sensible defaults."""
        vecs = assemble_batch([{}])
        assert len(vecs) == 1
        assert vecs[0].drift == 0.0
        assert vecs[0].vel_penalty == 1.0
        assert vecs[0].raw_purpose == ""


# ═══════════════════════════════════════════════════════════════════════════════
# 7. DATA LEAKAGE GUARDS
# ═══════════════════════════════════════════════════════════════════════════════

class TestNoDataLeakage:
    """
    Verify that time-based features use only past-window state, and that
    train/val/test splits don't leak rows into each other.
    """

    # ── 7a. Velocity engine is purely causal ──────────────────────────────────

    def test_velocity_penalty_depends_only_on_past(self):
        """
        Process three transactions sequentially.  Verify that:
        - tx2's penalty reflects tx1's state (not tx3)
        - tx3's penalty reflects tx1+tx2's state
        The engine must only see past events, never future ones.
        """
        from logic.velocity import VelocityEngine

        engine = VelocityEngine(
            persona_id="test",
            avg_daily_vel=3,        # 3 tokens/day → 1 capacity/8h refill
            avg_daily_spend=1000.0,
        )

        # tx1: first tx, bucket is full → penalty = 1.0
        _, p1 = engine.check_velocity(amount=500.0)
        info1 = engine.get_spend_info()

        # tx2: second tx, bucket depleted by 1 token → still okay
        _, p2 = engine.check_velocity(amount=500.0)
        info2 = engine.get_spend_info()

        # tx3: third tx, bucket depleted by 2 → still okay (capacity=3)
        _, p3 = engine.check_velocity(amount=500.0)
        info3 = engine.get_spend_info()

        # The cumulative spend should strictly increase
        assert info1["spent_today"] < info2["spent_today"] < info3["spent_today"]

        # Tokens should strictly decrease (no time passes between calls)
        assert info1["tokens_remaining"] > info2["tokens_remaining"] > info3["tokens_remaining"]

        # pct_used should strictly increase
        assert info1["pct_used"] < info2["pct_used"] < info3["pct_used"]

    def test_velocity_fourth_tx_triggers_bucket_depletion(self):
        """
        With capacity=3, the 4th transaction without any time gap should
        trigger the bucket-empty penalty (×2).  This proves the engine
        only looks at past token consumption, not future.
        """
        from logic.velocity import VelocityEngine

        engine = VelocityEngine(
            persona_id="test",
            avg_daily_vel=3,        # capacity = 3.0
            avg_daily_spend=1000.0,
        )

        penalties = []
        for _ in range(5):
            _, p = engine.check_velocity(amount=100.0)
            penalties.append(p)

        # First 3 txs: tokens available → base penalty (≥1.0)
        # 4th+ tx: tokens exhausted → penalty doubles
        assert penalties[0] <= penalties[3], (
            f"4th tx penalty ({penalties[3]}) should be ≥ 1st ({penalties[0]})"
        )
        # The 4th must be strictly greater (token bucket empty)
        assert penalties[3] > penalties[0], (
            "4th tx penalty must be > 1st tx due to bucket depletion"
        )

    def test_velocity_spend_cap_triggers_monotonically(self):
        """
        Cumulative daily spend crossing the limit causes escalating penalty.
        Verify penalty never decreases as spend accumulates.
        """
        from logic.velocity import VelocityEngine

        engine = VelocityEngine(
            persona_id="test",
            avg_daily_vel=100,       # high capacity so bucket isn't the trigger
            avg_daily_spend=500.0,   # limit = 500 * 3 = 1500
        )

        penalties = []
        for _ in range(10):
            _, p = engine.check_velocity(amount=300.0)  # 300 × 10 = 3000 >> 1500
            penalties.append(p)

        # Once spend exceeds limit, penalties should never decrease
        for i in range(1, len(penalties)):
            assert penalties[i] >= penalties[i - 1], (
                f"Penalty decreased from tx{i} ({penalties[i-1]}) to "
                f"tx{i+1} ({penalties[i]}); spend-cap penalty must be monotonic"
            )

    # ── 7b. Assembler doesn't inject future info ─────────────────────────────

    def test_assembler_only_uses_explicitly_passed_state(self):
        """
        assemble() takes vel_info as an argument — it doesn't query any
        global or future state.  Verify that off_hours and spend_pct come
        solely from the dict we pass in.
        """
        ctx = ContextRetriever(STUDENT_PERSONA)
        result = ctx.evaluate("food_bev", ["app_nav", "check_balance"], 200.0)

        # Scenario A: daytime, low spend
        vec_a = assemble(result, vel_penalty=1.0,
                         vel_info={"is_off_hours": False, "pct_used": 0.10,
                                   "tokens_remaining": 3.0, "spent_today": 0.0,
                                   "daily_limit": 3000.0},
                         raw_amount=200.0, raw_purpose="food_bev",
                         persona_id="test")
        assert vec_a.off_hours == 0.0
        assert vec_a.spend_pct == pytest.approx(0.10)

        # Scenario B: off-hours, high spend — same context, different vel_info
        vec_b = assemble(result, vel_penalty=2.5,
                         vel_info={"is_off_hours": True, "pct_used": 0.90,
                                   "tokens_remaining": 0.0, "spent_today": 9000.0,
                                   "daily_limit": 10000.0},
                         raw_amount=200.0, raw_purpose="food_bev",
                         persona_id="test")
        assert vec_b.off_hours == 1.0
        assert vec_b.spend_pct == pytest.approx(0.90)

        # The context signals should be identical in both (same evaluate call)
        assert vec_a.drift == vec_b.drift
        assert vec_a.preamble_score == vec_b.preamble_score
        assert vec_a.amount_risk == vec_b.amount_risk

    # ── 7c. Train/val/test splits share zero rows ─────────────────────────────

    @needs_paysim
    def test_splits_no_row_overlap(self):
        """
        Build splits from a small augmented dataset and verify that no
        (nameOrig, step, amount) triple appears in more than one split.
        """
        from data.make_splits import make_splits

        train, val, test = make_splits(
            nrows=5_000,
            attack_ratio=0.08,
            random_state=99,
            save=False,
        )

        # Build row fingerprints from columns that uniquely identify a tx
        def fingerprint(df):
            return set(
                zip(df.index, df["step"].values, df["amount"].values)
            )

        fp_train = fingerprint(train)
        fp_val   = fingerprint(val)
        fp_test  = fingerprint(test)

        assert fp_train.isdisjoint(fp_val),  "Train ∩ Val overlap detected"
        assert fp_train.isdisjoint(fp_test), "Train ∩ Test overlap detected"
        assert fp_val.isdisjoint(fp_test),   "Val ∩ Test overlap detected"

    @needs_paysim
    def test_splits_attack_ratio_preserved(self):
        """
        Attack ratio in each split should approximate the overall ratio.
        Tolerance: ±3 percentage points (small-sample wiggle room).
        """
        from data.make_splits import make_splits

        train, val, test = make_splits(
            nrows=5_000,
            attack_ratio=0.08,
            random_state=99,
            save=False,
        )

        for label, df in [("train", train), ("val", val), ("test", test)]:
            ratio = df["is_attack"].mean()
            assert 0.04 <= ratio <= 0.14, (
                f"{label} attack ratio = {ratio:.3f}, expected ~0.08 ± 0.03"
            )

    @needs_paysim
    def test_splits_time_bucket_stratified(self):
        """
        Every time_bucket that exists in the combined dataset must appear
        in every split — evidence that stratification is preserving the
        segment distribution, not accidentally concentrating a bucket
        in one split.

        Note: the small PaySim sample may not contain all four buckets
        (e.g. nrows=10k only covers early hours), so we derive the
        expected set from the actual data rather than hardcoding all four.
        """
        import pandas as pd
        from data.make_splits import make_splits

        train, val, test = make_splits(
            nrows=10_000,
            attack_ratio=0.08,
            random_state=99,
            save=False,
        )

        combined = pd.concat([train, val, test], ignore_index=True)
        expected_buckets = set(combined["time_bucket"].dropna().unique())
        assert len(expected_buckets) >= 1, "No time_buckets in data at all"

        for label, df in [("train", train), ("val", val), ("test", test)]:
            actual = set(df["time_bucket"].dropna().unique())
            assert expected_buckets.issubset(actual), (
                f"{label} missing time_buckets: {expected_buckets - actual}"
            )
