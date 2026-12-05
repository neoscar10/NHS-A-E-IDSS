# 22 | Deterministic operational inference and scenarios

N22 consumes the N21 v1.0.0 catalogue unchanged. A restricted interpreter evaluates all/any/eq/gt/gte/lt/lte in strong Kleene three-valued logic. Each expression stores its operands and true/false/null result; only true activates a rule. The first forward-chaining phase evaluates global guards, then scoped guards, then remaining primary rules; a derived fact (no_other_recommendations) enables the second fallback phase. No arbitrary expressions or LLM-generated advice. A trace includes all fifteen rules, including false, unknown and suppressed conditions and blockers. Identical action IDs are consolidated with all triggers preserved; deterministic priority and rule-ID order. Capacity and direction exclusivity are checked at runtime.

## Production API
```python
from src.models.inference_engine import InferenceEngine
from src.models.scenario_engine import PlanningAssumptions
engine = InferenceEngine(".")
result = engine.recommend("R0A", "2026-10-01", "E02", "snapshot",
    PlanningAssumptions(capacity_review_requested=True,
                        assumed_capacity=27000, capacity_comparable=True))
```
The API constructs its own N20 engine and obtains an available record with no observed target. A caller cannot supply a verification flag or editable forecast record to this API. N20 verifies N18 archived fold cutoffs; snapshot training dates are checked again. Any failed evidence retrieval produces global blocking advice, not a fallback forecast. An invalid N21 catalogue prevents construction. The internal synthetic fact adapter exists for unit tests only. Unknown profile/transition facts prevent fallback; archive transitions require adjacent scored origins and cannot be inferred for January 2026 using unavailable earlier archive rows. Snapshot transitions come from N20 causal history.

The scenario assumptions are explicit human inputs, not measurements: positive comparable historical reference (prefer same provider, same Type 1 calendar month one year earlier), nonnegative demand/width tolerance and comparable monthly attendance-handling capacity. No automatic reference is retrieved in this version; the user must confirm scope and comparability. Missing requested inputs are returned as unresolved. No default numerical tolerance. Report selected nominal interval and arithmetic, not actual capacity gaps, staffing estimates or probabilities. Exact boundary conditions follow N21. Invalid interval blocks width and capacity but not independent direction or profile advice. A valid zero forecast is not missing; relative width is undefined at zero. Later retrospective reliability evidence is explicitly explanatory only. Model comparison evaluates the four configurations but never replaces the selected model.

## Validation
Run in the existing virtual environment:
```powershell
python -m pip install -r requirements-n22.txt
python -m pytest -q tests/test_knowledge_base.py tests/test_inference_engine.py -rs
```
Open notebook 22. Its synthetic scenario is labelled; the real-data section uses the original verified N20 evidence when present. Local N20 modelling dependencies are needed for actual snapshot inference (requirements-n19.txt). CI exercises executable rules with synthetic data; original NHS evidence is not committed. N23 carries out the systematic scenario evaluation; the human evaluation protocol has not yet been run. Passing software tests does not validate operational usefulness. N22 made no model changes; the decision page was added to the application later.
