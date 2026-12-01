from __future__ import annotations
import math
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from causal_uplift.config import CampaignEconomics
from causal_uplift.guardrails import CreativeGuardrailVerdict, LaunchDecision
from causal_uplift.policy import OutcomeName, value_per_outcome


class CreativeAllocationRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    decision: LaunchDecision
    launch_eligible: bool
    quality_multiplier: float = Field(ge=0.0)
    matched_placements: list[str]
    assigned_customers: int = Field(ge=0)
    allocated_budget_usd: float = Field(ge=0.0)
    expected_net_profit_usd: float
    block_reason: str = ""


class CampaignAllocationPlan(BaseModel):
    """End-to-end targeting + creative spend plan with optional RCT holdout validation."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    outcome: OutcomeName
    total_audience: int = Field(ge=0)
    budget_cap_usd: float | None = Field(default=None, ge=0.0)
    contact_cost_usd: float = Field(ge=0.0)
    total_targeted: int = Field(ge=0)
    target_rate_pct: float = Field(ge=0.0, le=100.0)
    total_spend_usd: float = Field(ge=0.0)
    expected_incremental_profit_usd: float
    expected_roi_pct: float
    holdout_empirical_ate: float | None = None
    holdout_realized_profit_usd: float | None = None
    approved_creatives_count: int = Field(ge=0)
    blocked_creatives_count: int = Field(ge=0)
    launch_status: str
    creative_allocations: list[CreativeAllocationRow]


def allocate_campaign_budget(
    model_name: str,
    cate: np.ndarray,
    verdicts: list[CreativeGuardrailVerdict],
    outcome: OutcomeName = "visit",
    econ: CampaignEconomics | None = None,
    budget_cap_usd: float | None = None,
    max_impressions_per_creative: dict[str, int] | None = None,
    y_eval: np.ndarray | None = None,
    t_eval: np.ndarray | None = None,
) -> CampaignAllocationPlan:
    """Allocate campaign spend across approved creatives to maximize incremental net profit."""
    econ = econ or CampaignEconomics()
    cate_arr = np.asarray(cate, dtype=float)
    n = len(cate_arr)
    val = value_per_outcome(outcome, econ)
    cost = econ.contact_cost_usd

    approved = sorted(
        [v for v in verdicts if v.launch_eligible and v.quality_multiplier > 0.0],
        key=lambda v: (-v.quality_multiplier, -v.readiness_score, v.filename),
    )
    blocked = [v for v in verdicts if not (v.launch_eligible and v.quality_multiplier > 0.0)]

    if budget_cap_usd is None or cost <= 0.0:
        max_contacts = n
    else:
        max_contacts = min(n, int(math.floor(budget_cap_usd / cost)))

    order = np.lexsort((np.arange(n), -cate_arr))
    cursor = 0
    remaining_contacts = max_contacts
    selected_indices: list[int] = []
    rows: list[CreativeAllocationRow] = []
    total_exp_profit = 0.0

    for v in approved:
        tau_min = cost / (val * v.quality_multiplier) if val > 0.0 else float("inf")
        cap = remaining_contacts
        if max_impressions_per_creative and v.filename in max_impressions_per_creative:
            cap = min(cap, max(0, int(max_impressions_per_creative[v.filename])))

        avail = order[cursor:]
        if cap > 0 and len(avail) > 0:
            n_profitable = int(np.sum(cate_arr[avail] >= tau_min))
            take = min(n_profitable, cap)
        else:
            take = 0

        assigned = avail[:take]
        cursor += take
        remaining_contacts -= take
        selected_indices.extend(assigned.tolist())

        spend = round(take * cost, 2)
        exp_profit = (
            round(float(np.sum(cate_arr[assigned] * v.quality_multiplier * val - cost)), 2)
            if take > 0
            else 0.0
        )
        total_exp_profit += exp_profit
        rows.append(
            CreativeAllocationRow(
                filename=v.filename,
                decision=v.decision,
                launch_eligible=True,
                quality_multiplier=v.quality_multiplier,
                matched_placements=list(v.matched_placements),
                assigned_customers=take,
                allocated_budget_usd=spend,
                expected_net_profit_usd=exp_profit,
                block_reason="",
            )
        )

    for v in blocked:
        codes = [b.code for b in v.hard_blocks] or [w.code for w in v.soft_warnings]
        rows.append(
            CreativeAllocationRow(
                filename=v.filename,
                decision=v.decision,
                launch_eligible=False,
                quality_multiplier=0.0,
                matched_placements=list(v.matched_placements),
                assigned_customers=0,
                allocated_budget_usd=0.0,
                expected_net_profit_usd=0.0,
                block_reason=", ".join(codes) or v.decision,
            )
        )

    total_targeted = len(selected_indices)
    total_spend = round(total_targeted * cost, 2)
    total_exp_profit = round(total_exp_profit, 2)
    exp_roi = round((total_exp_profit / total_spend) * 100.0, 1) if total_spend > 0 else 0.0

    holdout_ate: float | None = None
    holdout_profit: float | None = None
    if y_eval is not None and t_eval is not None:
        if total_targeted == 0:
            holdout_ate = 0.0
            holdout_profit = 0.0
        else:
            y_sub = np.asarray(y_eval, dtype=float)[selected_indices]
            t_sub = np.asarray(t_eval, dtype=int)[selected_indices]
            if (t_sub == 1).any() and (t_sub == 0).any():
                emp_ate = float(y_sub[t_sub == 1].mean() - y_sub[t_sub == 0].mean())
                holdout_ate = round(emp_ate, 5)
                holdout_profit = round(total_targeted * emp_ate * val - total_spend, 2)
            else:
                holdout_ate = 0.0
                holdout_profit = round(-total_spend, 2)

    if not approved:
        status = "HALTED_NO_APPROVED_CREATIVES"
    elif total_targeted == 0:
        status = "HALTED_NO_PROFITABLE_AUDIENCE"
    else:
        status = "READY_TO_LAUNCH"

    return CampaignAllocationPlan(
        model_name=model_name,
        outcome=outcome,
        total_audience=n,
        budget_cap_usd=budget_cap_usd,
        contact_cost_usd=cost,
        total_targeted=total_targeted,
        target_rate_pct=round((total_targeted / n) * 100.0, 2) if n > 0 else 0.0,
        total_spend_usd=total_spend,
        expected_incremental_profit_usd=total_exp_profit,
        expected_roi_pct=exp_roi,
        holdout_empirical_ate=holdout_ate,
        holdout_realized_profit_usd=holdout_profit,
        approved_creatives_count=len(approved),
        blocked_creatives_count=len(blocked),
        launch_status=status,
        creative_allocations=rows,
    )
