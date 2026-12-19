"""
api/schemas.py
──────────────
Request and response models. FastAPI turns these into the OpenAPI schema,
which the React app turns into TypeScript types (openapi-typescript), so
the two sides can't drift apart.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Action = Literal["approve", "step_up", "block"]


class CostParamsIn(BaseModel):
    """Cost assumptions, in the dataset's currency. Omitted fields use the defaults."""
    liability: Optional[float] = Field(None, ge=0, le=1,
        description="Share of a missed fraud the provider absorbs (0.5 shared, 1.0 full)")
    stepup_friction: Optional[float] = Field(None, ge=0,
        description="Cost of asking a genuine customer to verify")
    stepup_catch_rate: Optional[float] = Field(None, ge=0, le=1,
        description="Share of fraud that step-up stops")
    investigation_cost: Optional[float] = Field(None, ge=0,
        description="Cost of reviewing a wrongly blocked customer")
    churn_prob: Optional[float] = Field(None, ge=0, le=1,
        description="Chance a wrongly blocked customer leaves")
    clv: Optional[float] = Field(None, ge=0, description="Value of a customer")


class CostParamsOut(BaseModel):
    liability: float
    stepup_friction: float
    stepup_catch_rate: float
    investigation_cost: float
    churn_prob: float
    clv: float
    block_cost: float


class Health(BaseModel):
    status: Literal["ok"]
    dataset: str
    model_version: str
    artifacts_created_at: str


class Period(BaseModel):
    period: str
    first_step: Optional[float]
    last_step: Optional[float]
    rows: int
    fraud: int
    fraud_rate: float


class Meta(BaseModel):
    dataset: str
    dataset_title: str
    currency: str
    currency_symbol: str
    time_unit: str
    model_version: str
    created_at: str
    periods: list[Period]
    features: list[str]
    feature_labels: dict[str, str]
    cost_defaults: CostParamsOut
    policy_models: list[str]
    notes: list[str]


class Outcome(BaseModel):
    n: int
    n_fraud: int
    approved: int
    stepped_up: int
    blocked: int
    genuine_stepped_up: int
    genuine_blocked: int
    fraud_caught_by_block: int
    fraud_sent_to_stepup: int
    fraud_approved: int
    fraud_pesos_total: float = Field(description="Fraud amount, dataset currency")
    fraud_pesos_stopped: float
    fraud_pesos_stopped_share: float
    provider_fraud_loss: float
    friction_cost: float
    wrong_block_cost: float
    total_cost: float
    t_block: Optional[float] = None
    t_stepup: Optional[float] = None


class Interval(BaseModel):
    total_cost_ci95: list[float]
    extra_cost_vs_cost_policy_ci95: list[float]
    share_cheaper_than_cost_policy: float


class BoundaryCurve(BaseModel):
    amount: list[float]
    p_low: list[float] = Field(description="Approve below this P(fraud)")
    p_high: list[float] = Field(description="Block at or above this P(fraud)")


class PolicyEvaluateIn(BaseModel):
    params: CostParamsIn = CostParamsIn()
    model: str = "lgbm"
    bootstrap: bool = Field(False, description="Add 95% intervals (slower, ~0.2 s)")


class PolicyEvaluateOut(BaseModel):
    model: str
    params: CostParamsOut
    tuned_on: str
    evaluated_on: str
    results: dict[str, Outcome]
    intervals: Optional[dict[str, Interval]] = None
    boundaries: BoundaryCurve


class PolicyPoints(BaseModel):
    """A sample of test transactions for the amount × P(fraud) chart."""
    model: str
    amount: list[float]
    p: list[float]
    is_fraud: list[int]
    sampled_genuine_share: float


class ScoreIn(BaseModel):
    row_id: Optional[int] = Field(None, description="A test-period transaction")
    transaction: Optional[dict[str, float]] = Field(
        None, description="Raw fields (creditcard: Time, V1..V28, Amount)")
    params: CostParamsIn = CostParamsIn()


class Reason(BaseModel):
    feature: str
    label: str
    value: str
    shap: float
    direction: Literal["raises risk", "lowers risk"]


class ScoreOut(BaseModel):
    row_id: Optional[int]
    amount: float
    p_fraud: float
    expected_costs: dict[Action, float]
    decision: Action
    p_low: float
    p_high: float
    reasons: list[Reason]
    is_fraud: Optional[int] = Field(None, description="True label, test rows only")
    params: CostParamsOut


class TxRow(BaseModel):
    row_id: int
    time: float
    amount: float
    p_fraud: float
    decision: Action
    is_fraud: int


class TxPage(BaseModel):
    total: int
    offset: int
    rows: list[TxRow]


class ReplayIn(BaseModel):
    params: CostParamsIn = CostParamsIn()
    model: str = "lgbm"
    offset: int = Field(0, ge=0)
    limit: int = Field(200, ge=1, le=5000)


class ReplayTotals(BaseModel):
    processed: int
    approved: int
    stepped_up: int
    blocked: int
    fraud_seen: int
    fraud_pesos_stopped: float
    total_cost: float


class ReplayOut(BaseModel):
    total: int
    offset: int
    rows: list[TxRow]
    totals_through_page: ReplayTotals


# ── Results page ─────────────────────────────────────────────────────────────

class BinaryMetrics(BaseModel):
    precision: float
    recall: float
    flagged: int


class ModelMetrics(BaseModel):
    pr_auc: float = Field(description="Average precision on raw scores (ranking)")
    pr_auc_ci95: list[float]
    brier: float
    mean_p: float
    at_half: BinaryMetrics = Field(description="Flag when calibrated P(fraud) >= 0.5")


class RuleMetrics(BinaryMetrics):
    name: str


class Baselines(BaseModel):
    base_rate_pr_auc: float = Field(description="PR-AUC of a random ranking = fraud rate")
    rule: Optional[RuleMetrics] = None
    isFlaggedFraud: Optional[BinaryMetrics] = None


class PRCurve(BaseModel):
    recall: list[float]
    precision: list[float]


class CalibrationCurve(BaseModel):
    mean_predicted: list[float]
    fraction_fraud: list[float]


class ShapItem(BaseModel):
    feature: str
    label: str
    mean_abs_shap: float


class PolicyComparison(BaseModel):
    params: CostParamsOut
    tuned_on: str
    evaluated_on: str
    results: dict[str, Outcome]
    intervals: dict[str, Interval]


class SensitivityRow(BaseModel):
    stepup_friction: float
    liability: float
    cost_policy_total: float
    fixed_threshold_total: float
    fixed_two_thresholds_total: float
    cost_policy_stepped_up: int
    extra_cost_fixed_vs_policy_ci95: list[float]
    extra_cost_fixed2_vs_policy_ci95: list[float]


class ResultsOut(BaseModel):
    model_version: str
    created_at: str
    dataset_title: str
    currency: str
    currency_symbol: str
    periods: list[Period]
    test_period: Period
    models: dict[str, ModelMetrics]
    baselines: Baselines
    pr_curves: dict[str, PRCurve]
    calibration: dict[str, CalibrationCurve]
    shap_global: list[ShapItem]
    policy: dict[str, PolicyComparison] = Field(description="Keyed by model")
    sensitivity: list[SensitivityRow]
    notes: list[str]


# ── Scenario mode (simulated; never part of a reported metric) ───────────────

AttackType = Literal["session_hijack", "cnp", "cred_stuffing", "account_drain"]


class ScenarioPersona(BaseModel):
    persona_id: str
    label: str
    income_range: str
    age_group: str
    platform: str
    usage_frequency: str
    avg_daily_velocity: int
    avg_daily_spend: float
    primary_purposes: list[str]


class ScenarioAttack(BaseModel):
    id: AttackType
    label: str
    description: str


class ScenarioOptions(BaseModel):
    synthetic: Literal[True] = True
    banner: str
    currency: str
    currency_symbol: str
    personas: list[ScenarioPersona]
    attacks: list[ScenarioAttack]
    params: CostParamsOut


class ScenarioIn(BaseModel):
    persona_id: str
    attacks: list[AttackType] = Field(default_factory=lambda: ["session_hijack", "cnp", "cred_stuffing", "account_drain"])
    strength: float = Field(1.0, ge=0, le=3, description="Multiplier on the assumed signal weights")
    attack_visibility: float = Field(0.0, ge=0, le=1,
        description="Share of attacks given a base score from real fraud rows")
    seed: int = Field(0, ge=0)


class ScenarioPersonaRun(BaseModel):
    persona_id: str
    label: str
    typical_payment: float
    starting_balance: float


class ScenarioKind(BaseModel):
    kind: str
    label: str
    n: int
    amount: float
    mean_preamble: float
    mean_drift: float
    mean_amount_risk: float
    burst_share: float
    mean_p_base: float
    mean_p_context: float
    without: dict[Action, int]
    with_: dict[Action, int] = Field(alias="with")
    stopped_share_without: Optional[float]
    stopped_share_with: Optional[float]

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


class ScenarioRow(BaseModel):
    kind: str
    amount: float
    purpose: str
    session_events: int
    preamble: float
    drift: float
    amount_risk: float
    burst: bool
    p_base: float
    p_context: float
    decision_without: Action
    decision_with: Action


class ScenarioOut(BaseModel):
    synthetic: Literal[True]
    banner: str
    currency: str
    currency_symbol: str
    persona: ScenarioPersonaRun
    settings: ScenarioIn
    params: CostParamsOut
    signal_weights: dict[str, float]
    without_context: Outcome
    with_context: Outcome
    by_kind: list[ScenarioKind]
    sample: list[ScenarioRow]
    assumptions: list[str]
