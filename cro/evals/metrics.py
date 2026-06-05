def evidence_coverage(answer: str, evidence: list[dict]) -> float:
    if not evidence:
        return 0.0
    mentioned = sum(1 for item in evidence if item.get("name", "").lower() in answer.lower())
    return round(mentioned / len(evidence), 4)


def novelty_score(recommendations: list[dict]) -> float:
    dependency_terms = ("dependency", "criticality", "propagated", "system")
    if not recommendations:
        return 0.0
    hits = sum(any(term in rec.get("explanation", "").lower() for term in dependency_terms) for rec in recommendations)
    return round(hits / len(recommendations), 4)

