# 21 | Operational knowledge base

## Scope
Fifteen proposed advisory rules connect N20 forecasting facts and frozen operational profiles to human-led planning considerations. N21 defines and statically validates the contract. The inference engine (N22) and the application's decision page use it later. It does not establish operational effectiveness.

The five JSON assets are version 1.0.0: operational_rules.json, fact_dictionary.json, evidence_registry.json, conflict_policy.json and rule_schema.json. External sources provide contextual rationale, not approval or validation of the thresholds. Project findings are reported N15–N20 evidence; refer to the archived experimental outputs for reproducibility. N19 group reliability is post-evaluation context and must not be represented as an original-date forecast fact.

## N22 implementation contract
Build facts from a verified N20 record, not a user-editable evidence flag. Invalid/unavailable forecast or unknown integrity/temporal status must become false for the fail-closed guards. Validate target T, origin T-2, decision date T minus one day and applicable training cutoff. No actual target values as inference inputs. Preserve null as unknown, never zero or false. Evaluate restricted declarative all/any/eq/gt/gte/lt/lte with strong Kleene three-valued logic; only true fires. Validate numeric types, finite values, units and domain constraints before comparison; no arbitrary expression execution.

A requested historical comparison needs a positive comparable reference (same provider, Type 1 scope and target calendar month in previous year preferred) and explicit nonnegative percent tolerance. Zero reference makes relative change undefined; R03 requests comparable reference. No threshold is a default NHS policy. A requested width comparison needs a valid interval, positive forecast and explicit nonnegative relative width tolerance. Missing requested assumptions must be reported as unresolved, not silently treated as safe. Unrequested optional comparisons do not trigger missing-input advice. A capacity assumption is optional, explicitly user supplied, finite, nonnegative and comparable in provider, month and attendance units. The selected interval must have 0 <= L <= prediction <= U. Capacity cases are C<L, L<=C<prediction, prediction<=C<U, C>=U; exactly one for valid context including equality/degenerate interval. Display gaps forecast-C and U-C as arithmetic only, never probabilities or actual shortfalls. R09/R10 are strict comparisons against +/- tolerance; exact equality triggers neither.

Evaluate R01/R02 first; if either fires, suppress all non-global advice. R03 blocks only direction, R06 blocks only interval width and capacity. Unknown preceding profile prevents a transition claim; gaps never bridge. Record false/unknown/suppressed rules and reasons in the trace. Consolidate identical action IDs, retain all original triggers and use highest priority P0>P1>P2>P3, ties by rule ID. R14 is a specific scenario result, not routine fallback; cannot override P1/P2. Compute R15 only after R01–R14 are resolved, with required review facts known and no other action. Core completeness means known evidence, timing, interval, cluster, envelope and preceding-state/transition facts; any requested unresolved scenario also prevents fallback. No clinical classifications, OPEL calculation, staffing numbers or automatic decisions.

## Assurance and evaluation
The loader checks JSON syntax, duplicate keys, version, rule schema, evidence resolution, operand types/units, canonical rule inventory, proposed status, human-review flag and priority/conflict contracts. Asset SHA-256 fingerprints are calculated on load to identify the reviewed version; they are not a signed external approval. Static tests do not establish inference correctness; N22/N23 must separately test executable boundary cases, missing values, conflicting conditions, trace completeness and human agreement. Expert relevance and usefulness remain unmeasured. All recommendations require human interpretation.

## Run
```powershell
python -m pip install -r requirements-n21.txt
python -m pytest -q tests/test_knowledge_base.py -rs
```
Open notebooks/21_knowledge_base.ipynb for the auditable inventory. No NHS dataset is required to validate N21 assets. Original evidence is needed to reproduce the underlying research metrics. No changes to models, calibration or historical evaluation.
