"""N22 scenario arithmetic. Explicit human assumptions; no capacity prediction."""
from dataclasses import dataclass
from decimal import Decimal, localcontext
import math


@dataclass(frozen=True)
class PlanningAssumptions:
    selected_level: float = .80
    demand_review_requested: bool = False
    historical_reference: float | None = None
    reference_comparable: bool | None = None
    demand_tolerance_pct: float | None = None
    width_review_requested: bool = False
    width_tolerance_pct: float | None = None
    capacity_review_requested: bool = False
    assumed_capacity: float | None = None
    capacity_comparable: bool | None = None

    def __post_init__(self):
        if type(self.selected_level) not in (int,float) or self.selected_level not in (.8,.95):
            raise ValueError("Select a nominal 80% or 95% interval")
        for name in ("demand_review_requested","width_review_requested","capacity_review_requested"):
            if type(getattr(self,name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("reference_comparable","capacity_comparable"):
            value=getattr(self,name)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{name} must be boolean or unknown")
        for name in ("historical_reference","demand_tolerance_pct","width_tolerance_pct","assumed_capacity"):
            value=getattr(self,name)
            if value is not None and nonnegative(value) is None:
                raise ValueError(f"{name} must be finite and nonnegative")


def nonnegative(value):
    if type(value) not in (int,float):
        return None
    try:
        value=float(value)
    except (ValueError,OverflowError):
        return None
    return value if math.isfinite(value) and value>=0 else None


def percent_difference(value,reference):
    """Decimal arithmetic on supplied decimal representations, then finite float."""
    if value is None or reference is None or reference<=0:
        return None
    with localcontext() as ctx:
        ctx.prec=40
        change=(Decimal(str(value))-Decimal(str(reference)))*100/Decimal(str(reference))
    result=float(change)
    return result if math.isfinite(result) else None


def scenario_facts(prediction,lower,upper,interval_valid,assumptions):
    a=assumptions
    reference=nonnegative(a.historical_reference)
    tolerance=nonnegative(a.demand_tolerance_pct)
    capacity=nonnegative(a.assumed_capacity)
    width_tolerance=nonnegative(a.width_tolerance_pct)
    if not a.demand_review_requested:
        reference_status="not_requested"
    elif reference is None:
        reference_status="missing"
    elif a.reference_comparable is not True:
        reference_status="incomparable"
    elif reference==0:
        reference_status="zero"
    else:
        reference_status="valid"
    change=percent_difference(prediction,reference) if reference_status=="valid" else None
    width=None
    if interval_valid and prediction is not None and prediction>0:
        with localcontext() as ctx:
            ctx.prec=40
            width=float((Decimal(str(upper))-Decimal(str(lower)))*100/Decimal(str(prediction)))
        if not math.isfinite(width):
            width=None
    demand_ok=bool(a.demand_review_requested and reference_status=="valid" and change is not None and tolerance is not None)
    width_ok=bool(a.width_review_requested and width is not None and width_tolerance is not None)
    capacity_ok=bool(a.capacity_review_requested and interval_valid and capacity is not None and a.capacity_comparable is True)
    issues=[]
    if a.demand_review_requested and not demand_ok:
        issues.append({"context":"demand","reason":"Provide a positive comparable historical reference and explicit tolerance; percentage change must be finite."})
    if a.width_review_requested and not width_ok:
        issues.append({"context":"width","reason":"A valid interval, positive prediction and explicit width tolerance are required."})
    if a.capacity_review_requested and not capacity_ok:
        issues.append({"context":"capacity","reason":"Provide a comparable nonnegative monthly attendance-handling assumption and valid interval."})
    facts={"demand_review_requested":a.demand_review_requested,"historical_reference":reference,
           "reference_comparable":a.reference_comparable,"reference_status":reference_status,
           "demand_tolerance_pct":tolerance,"negative_demand_tolerance_pct":-tolerance if tolerance is not None else None,
           "demand_change_pct":change,"demand_context_valid":demand_ok,
           "width_review_requested":a.width_review_requested,"width_tolerance_pct":width_tolerance,
           "relative_width_pct":width,"width_context_valid":width_ok,
           "capacity_review_requested":a.capacity_review_requested,"assumed_capacity":capacity,
           "capacity_comparable":a.capacity_comparable,"capacity_context_valid":capacity_ok}
    arithmetic={}
    if demand_ok:
        arithmetic["demand"]={"reference":reference,"point_change_pct":change,
          "lower_change_pct":percent_difference(lower,reference) if interval_valid else None,
          "upper_change_pct":percent_difference(upper,reference) if interval_valid else None,
          "tolerance_pct":tolerance,"reference_source":"explicit human scenario; comparability asserted by user"}
    if width_ok:
        arithmetic["width"]={"relative_width_pct":width,"tolerance_pct":width_tolerance}
    if capacity_ok:
        arithmetic["capacity"]={"assumed_capacity":capacity,"forecast_minus_assumption":prediction-capacity,
          "lower_minus_assumption":lower-capacity,"upper_minus_assumption":upper-capacity,
          "nominal_level":a.selected_level,"unit":"monthly Type 1 attendances",
          "interpretation":"Scenario arithmetic only; not a measured shortfall, staffing estimate or exceedance probability."}
    return facts,issues,arithmetic
