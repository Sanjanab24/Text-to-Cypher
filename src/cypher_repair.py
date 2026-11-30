"""Conservative schema- and value-aware repairs for generated read-only Cypher.

The generator remains the source of the query.  This module only proposes a repaired
variant when the question and the extracted Neo4j schema give high-confidence evidence
that a literal, numeric threshold, or projection is malformed.  The original candidate
is always retained and can still be selected by execution guidance.
"""
import difflib
import re
from functools import lru_cache

from neo4j import READ_ACCESS

from serialize import SCHEMAS


_NODE_ALIAS = re.compile(r"\((?P<alias>[A-Za-z_]\w*)\s*:\s*(?P<label>[A-Za-z_]\w*)")
_REL_ALIAS = re.compile(r"\[(?P<alias>[A-Za-z_]\w*)\s*:\s*(?P<label>[A-Za-z_]\w*)")
_STRING_COMPARISON = re.compile(
    r"(?P<alias>[A-Za-z_]\w*)\.(?P<prop>[A-Za-z_]\w*)\s*=\s*'(?P<value>[^']*)'"
)
_NUMERIC_COMPARISON = re.compile(r"(?P<expr>[A-Za-z_]\w*\.[A-Za-z_]\w*)\s*>\s*(?P<value>\d+(?:\.\d+)?)")
_MULTIPLIERS = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_CATALOG_CACHE = {}


def _aliases(cypher):
    aliases = {m["alias"]: ("node", m["label"]) for m in _NODE_ALIAS.finditer(cypher)}
    aliases.update({m["alias"]: ("rel", m["label"]) for m in _REL_ALIAS.finditer(cypher)})
    return aliases


def _schema_properties(graph, kind, label):
    schema = SCHEMAS[graph]
    source = schema["node_props"] if kind == "node" else schema["rel_props"]
    return {item["property"] for item in source.get(label, [])}


@lru_cache(maxsize=128)
def _property_owner(graph, prop):
    schema = SCHEMAS[graph]
    owners = []
    for kind, source in (("node", schema["node_props"]), ("rel", schema["rel_props"])):
        for label, props in source.items():
            if any(item["property"] == prop for item in props):
                owners.append((kind, label))
    return tuple(owners)


def _catalog_query(kind, label, prop):
    if kind == "node":
        return f"MATCH (x:`{label}`) WHERE x.`{prop}` IS NOT NULL RETURN DISTINCT x.`{prop}` AS value LIMIT 1000"
    return f"MATCH ()-[x:`{label}`]->() WHERE x.`{prop}` IS NOT NULL RETURN DISTINCT x.`{prop}` AS value LIMIT 1000"


def _catalog(driver, graph, kind, label, prop):
    """Read a bounded, cached enum catalog. A failed lookup simply leaves the query unchanged."""
    key = (graph, kind, label, prop)
    if key in _CATALOG_CACHE:
        return _CATALOG_CACHE[key]
    try:
        database = "aml" if graph == "aml" else graph
        with driver.session(database=database, default_access_mode=READ_ACCESS) as session:
            values = [record["value"] for record in session.run(_catalog_query(kind, label, prop))]
    except Exception:
        values = []
    _CATALOG_CACHE[key] = values
    return values


def _canonical_value(value, options):
    strings = [option for option in options if isinstance(option, str)]
    by_lower = {option.lower(): option for option in strings}
    if value.lower() in by_lower:
        return by_lower[value.lower()]
    # Singular/plural and close spelling/demonym matches are accepted only when unambiguous.
    key = value.lower().rstrip("s")
    candidates = [option for option in strings if option.lower().rstrip("s") == key]
    if len(candidates) == 1:
        return candidates[0]
    close = difflib.get_close_matches(value.lower(), list(by_lower), n=2, cutoff=0.76)
    return by_lower[close[0]] if len(close) == 1 else value


def _amount_from_question(question):
    match = re.search(r"(?:more than|greater than|above|over)\s+(\d+(?:[.,]\d+)?)\s+"
                      r"(thousand|million|billion)\b", question.lower())
    if not match:
        return None
    return int(float(match.group(1).replace(",", "")) * _MULTIPLIERS[match.group(2)])


def _add_non_null_filter(cypher, expression):
    if re.search(rf"\b{re.escape(expression)}\s+IS\s+NOT\s+NULL\b", cypher, re.IGNORECASE):
        return cypher
    marker = re.search(r"\b(RETURN|WITH)\b", cypher, re.IGNORECASE)
    if not marker:
        return cypher
    prefix, suffix = cypher[:marker.start()], cypher[marker.start():]
    if re.search(r"\bWHERE\b", prefix, re.IGNORECASE):
        return prefix.rstrip() + f" AND {expression} IS NOT NULL " + suffix.lstrip()
    return prefix.rstrip() + f" WHERE {expression} IS NOT NULL " + suffix.lstrip()


def repair(question, cypher, graph, driver=None):
    """Return ``(repaired_cypher, notes)`` without changing an unsupported candidate."""
    repaired, notes = cypher, []
    aliases = _aliases(repaired)

    if driver is not None:
        for match in list(_STRING_COMPARISON.finditer(repaired)):
            owner = aliases.get(match["alias"])
            if owner is None or match["prop"] not in _schema_properties(graph, *owner):
                continue
            canonical = _canonical_value(match["value"], _catalog(driver, graph, *owner, match["prop"]))
            if canonical != match["value"]:
                repaired = repaired.replace(match.group(0),
                                            f"{match['alias']}.{match['prop']} = '{canonical}'", 1)
                notes.append(f"canonicalized {match['prop']}")

    amount = _amount_from_question(question)
    numeric = list(_NUMERIC_COMPARISON.finditer(repaired))
    if amount is not None and len(numeric) == 1 and "amount" in numeric[0]["expr"].lower():
        current = numeric[0]
        if int(float(current["value"])) != amount:
            repaired = repaired[:current.start("value")] + str(amount) + repaired[current.end("value"):]
            notes.append("normalized numeric magnitude")

    # A list question over one categorical field generally asks for the set of values, not duplicate rows.
    projection = re.search(r"\bRETURN\s+(?:DISTINCT\s+)?(?P<field>[A-Za-z_]\w*\.[A-Za-z_]\w*)\s*$",
                           repaired, re.IGNORECASE)
    asks_for_values = re.search(r"\b(which|what are|list)\b", question, re.IGNORECASE)
    categorical = projection and re.search(r"(currenc(?:y|ies)|formats?|patterns?|types?|countries)\b",
                                            question, re.IGNORECASE)
    if projection and asks_for_values and categorical and "DISTINCT" not in repaired.upper():
        repaired = repaired[:projection.start()] + f"RETURN DISTINCT {projection['field']}"
        notes.append("deduplicated categorical projection")
        projection = re.search(r"\bRETURN\s+DISTINCT\s+(?P<field>[A-Za-z_]\w*\.[A-Za-z_]\w*)\s*$",
                               repaired, re.IGNORECASE)
    if projection and "DISTINCT" in repaired.upper():
        field = projection["field"]
        repaired_with_filter = _add_non_null_filter(repaired, field)
        if repaired_with_filter != repaired:
            repaired = repaired_with_filter
            notes.append("excluded null categorical values")

    # "attempt" maps to the only schema property that represents an attempt identifier.
    if ("attempt" in question.lower() and re.search(r"\b(each|per)\b", question, re.IGNORECASE)
            and re.search(r"count\(\s*t\s*\)", repaired, re.IGNORECASE)):
        repaired = re.sub(r"count\(\s*t\s*\)", "count(DISTINCT t.attempt_id)", repaired,
                          flags=re.IGNORECASE)
        repaired = _add_non_null_filter(repaired, "t.laundering_pattern")
        notes.append("counted distinct attempts by pattern")

    return repaired, notes


def repair_candidates(driver, question, candidates, graph):
    """Put high-confidence repaired candidates before their unmodified originals, without duplicates."""
    output, seen = [], set()
    for candidate in candidates:
        repaired, notes = repair(question, candidate, graph, driver)
        for query in ([repaired, candidate] if notes else [candidate]):
            if query not in seen:
                output.append(query)
                seen.add(query)
    return output
