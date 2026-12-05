"""N21 declarative knowledge base loader and static validation (no inference)."""
from pathlib import Path
import hashlib
import json
import math
from jsonschema import Draft202012Validator

VERSION = "1.0.0"
FILES = ("operational_rules.json", "fact_dictionary.json", "evidence_registry.json",
         "conflict_policy.json", "rule_schema.json")
RULE_IDS = tuple(f"R{i:02d}" for i in range(1, 16))
EVIDENCE_IDS = {f"S{i:02d}" for i in range(1, 8)} | {f"EVID{i:02d}" for i in range(1, 9)}
PRIORITIES = ("P0", "P1", "P2", "P3")
NUMERIC = {"integer", "number"}
EXPECTED_PRIORITIES = ("P0","P0","P1","P1","P2","P0","P2","P1","P2","P2","P1","P2","P2","P3","P3")


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def load_knowledge_base(repo):
    root = Path(repo) / "knowledge_base"
    documents, hashes = {}, {}
    for name in FILES:
        raw = (root / name).read_bytes()
        documents[name] = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                                     parse_constant=_reject_constant)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    validate_knowledge_base(documents)
    return {"rules":documents["operational_rules.json"]["rules"],
            "facts":documents["fact_dictionary.json"]["facts"],
            "evidence":documents["evidence_registry.json"]["entries"],
            "policy":documents["conflict_policy.json"], "sha256":hashes,
            "version":VERSION,"status":"static_validation_passed"}


def _literal_valid(value, definition):
    kind = definition["type"]
    if kind == "boolean":
        valid = type(value) is bool
    elif kind == "integer":
        valid = type(value) is int
    elif kind == "number":
        valid = type(value) in (int, float) and math.isfinite(value)
    elif kind in ("string","date"):
        valid = type(value) is str
    else:
        valid = False
    if not valid:
        return False
    if "enum" in definition and value not in definition["enum"]:
        return False
    if kind in NUMERIC:
        if "minimum" in definition and value < definition["minimum"]:
            return False
        if "maximum" in definition and value > definition["maximum"]:
            return False
    return True


def condition_facts(node, facts):
    """Validate operand types and return all referenced fact names; never eval code."""
    if "all" in node or "any" in node:
        key = "all" if "all" in node else "any"
        return set().union(*(condition_facts(child, facts) for child in node[key]))
    left = node["fact"]
    if left not in facts:
        raise ValueError(f"Unknown fact: {left}")
    definition = facts[left]
    op = node["operator"]
    if op != "eq" and definition["type"] not in NUMERIC:
        raise ValueError(f"Ordered comparison requires numeric fact: {left}")
    if "rhs_fact" in node:
        right = node["rhs_fact"]
        if right not in facts:
            raise ValueError(f"Unknown fact: {right}")
        other = facts[right]
        if definition["type"] != other["type"] and not {definition["type"],other["type"]} <= NUMERIC:
            raise ValueError("Incompatible operand types")
        if definition.get("unit") != other.get("unit"):
            raise ValueError("Incompatible operand units")
        return {left,right}
    if not _literal_valid(node["value"],definition):
        raise ValueError(f"Invalid literal for fact: {left}")
    return {left}


def validate_knowledge_base(documents):
    if set(documents) != set(FILES):
        raise ValueError("Knowledge asset inventory mismatch")
    catalogue, dictionary, evidence, policy, schema = (documents[name] for name in FILES)
    for obj in (catalogue,dictionary,evidence,policy):
        if obj.get("version") != VERSION:
            raise ValueError("Knowledge asset version mismatch")
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(catalogue)
    facts = dictionary["facts"]
    if not facts or any(not isinstance(k,str) or not k or
                       v.get("type") not in {"boolean","integer","number","date","string","object"} or
                       type(v.get("nullable")) is not bool or not v.get("source") or not v.get("description")
                       for k,v in facts.items()):
        raise ValueError("Invalid fact dictionary")
    entries = evidence["entries"]
    ids = [v["id"] for v in entries]
    if set(ids) != EVIDENCE_IDS or len(ids) != len(set(ids)):
        raise ValueError("Evidence inventory mismatch")
    for item in entries:
        if item.get("rule_validation") is not False or not item.get("contribution") or not item.get("title"):
            raise ValueError("Unsupported evidence validation claim")
        if item["id"].startswith("S"):
            if item.get("kind") != "external" or not item.get("url","").startswith("https://"):
                raise ValueError("Invalid external evidence reference")
        elif item.get("kind") != "project" or item.get("availability") != "post_evaluation_research_context" or not item.get("method_path"):
            raise ValueError("Invalid experimental evidence context")
    rules = catalogue["rules"]
    if tuple(r["rule_id"] for r in rules) != RULE_IDS:
        raise ValueError("Rule IDs missing, duplicated or out of canonical order")
    if tuple(r["priority"] for r in rules) != EXPECTED_PRIORITIES:
        raise ValueError("Canonical priority mismatch")
    by_id = {r["rule_id"]:r for r in rules}
    for r in rules:
        if not set(r["evidence_refs"]) <= EVIDENCE_IDS:
            raise ValueError("Unresolved evidence reference")
        used = condition_facts(r["conditions"],facts)
        if "historical_reliability_context" in used or "review_status" in used:
            raise ValueError("Explanatory or human review fields cannot trigger rules")
        if r["rule_id"] != "R15" and used & {"no_other_recommendations","review_facts_complete"}:
            raise ValueError("Fallback facts used in primary rules")
    if tuple(policy["priority_order"]) != PRIORITIES or policy["tie_break"] != "ascending_rule_id":
        raise ValueError("Conflict priority contract mismatch")
    if policy["global_guards"] != ["R01","R02"] or policy["scoped_blocks"] != {"R03":["demand_direction"],"R06":["width","capacity"]}:
        raise ValueError("Blocking policy mismatch")
    for rid in policy["global_guards"]:
        if by_id[rid]["scope"] != "global" or by_id[rid].get("blocks") != ["all_non_global"]:
            raise ValueError("Global guard mismatch")
    for rid, scopes in policy["scoped_blocks"].items():
        if by_id[rid].get("blocks") != scopes:
            raise ValueError("Scoped guard mismatch")
    if policy["capacity_exclusive"] != ["R11","R12","R13","R14"] or policy["direction_exclusive"] != ["R09","R10"]:
        raise ValueError("Exclusive rule groups mismatch")
    if [x["id"] for x in policy["conflicts"]] != [f"CF{i:02d}" for i in range(1,11)]:
        raise ValueError("Conflict policy inventory mismatch")
    if any(not x.get("situation") or not x.get("resolution") for x in policy["conflicts"]):
        raise ValueError("Incomplete conflict policy")
    fallback = by_id["R15"]
    if fallback.get("phase") != "fallback" or fallback["scope"] != "fallback" or condition_facts(fallback["conditions"],facts) != {"review_facts_complete","no_other_recommendations"}:
        raise ValueError("Fallback contract mismatch")
    if any("phase" in r for r in rules[:-1]):
        raise ValueError("Only R15 may be fallback")
    return True
