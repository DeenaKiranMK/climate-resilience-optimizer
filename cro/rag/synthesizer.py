import requests

from cro.config import get_settings
from cro.ml.explain import explain_asset_risk
from cro.ml.scenario import run_2050_scenario
from cro.optimization.planner import optimize_adaptation_plan


def synthesize_answer(graph, query: str, retrieval: dict, budget_musd: float = 250) -> dict:
    scenario = run_2050_scenario(graph)
    focus = _detect_query_focus(graph, query, retrieval)
    adjusted_risks = _adjust_risks_for_query(graph, scenario["propagated_risks"], focus)
    relevance = _asset_relevance(graph, retrieval, focus)
    recommendations = optimize_adaptation_plan(graph, adjusted_risks, budget_musd=budget_musd, relevance=relevance)
    local_answer = _fallback_answer(graph, query, recommendations, focus, relevance)
    llm_answer = _llm_answer(query, retrieval, local_answer)
    return {
        "answer": llm_answer or local_answer,
        "scenario": {**scenario, "query_adjusted_risks": adjusted_risks, "focus": focus, "asset_relevance": relevance},
        "recommendations": [item.model_dump() for item in recommendations],
        "evidence": retrieval["evidence"],
    }


def _fallback_answer(graph, query: str, recommendations, focus: dict, relevance: dict[str, float]) -> str:
    intent = focus["intent"]
    lines = [
        f"For query: {query}",
        f"Detected decision intent: {intent}. Recommendations are ranked by retrieved graph evidence, query focus, propagated climate risk, criticality, population served, and intervention effectiveness.",
    ]
    if focus["asset_terms"] or focus["hazard_terms"]:
        lines.append(
            "Detected focus: "
            f"assets={', '.join(focus['asset_terms']) or 'all'}; "
            f"hazards={', '.join(focus['hazard_terms']) or 'all'}."
        )
    if focus["region_terms"]:
        lines.append(
            "Note: the current CSVs are demo coastal-city data. Karnataka-specific answers need Karnataka assets and hazards loaded into cro/data/sample."
        )
    for idx, rec in enumerate(recommendations, start=1):
        factors = "; ".join(explain_asset_risk(graph, rec.asset_id)[:3])
        lines.append(
            f"{idx}. {rec.adaptation} for {rec.asset_name}: invest ${rec.investment_musd:.0f}M, "
            f"expected risk reduction {rec.expected_risk_reduction:.2f}, relevance {relevance.get(rec.asset_id, 0.65):.2f}. Evidence: {factors}."
        )
    if intent == "counterfactual":
        lines.append("Counterfactual read: assets not selected under this budget lose protection first; compare by raising or lowering the budget slider.")
    elif intent == "dependency":
        lines.append("Dependency read: interventions on power, roads, and water can reduce downstream failures even when they are not the originally mentioned asset.")
    elif intent == "equity":
        lines.append("Equity read: housing and vulnerable-zone interventions may need a protected social-resilience allocation because pure system criticality can underfund them.")
    else:
        lines.append("Trade-off: the optimizer favors high-risk, high-criticality assets, so equity-specific measures should be reviewed separately.")
    return "\n".join(lines)


def _llm_answer(query: str, retrieval: dict, local_answer: str) -> str | None:
    settings = get_settings()
    if settings.llm_provider.lower() == "groq":
        return _groq_answer(query, retrieval, local_answer)
    return _ollama_answer(query, retrieval, local_answer)


def _ollama_answer(query: str, retrieval: dict, local_answer: str) -> str | None:
    settings = get_settings()
    prompt = (
        "You are CRO, a climate infrastructure GraphRAG assistant. Rewrite the deterministic analysis "
        "into a concise executive answer. Do not invent facts beyond the evidence.\n\n"
        f"Query: {query}\nEvidence node count: {len(retrieval['evidence'])}\nAnalysis:\n{local_answer}"
    )
    try:
        response = requests.post(
            f"{settings.ollama_base_url}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=8,
        )
        response.raise_for_status()
        return response.json().get("response")
    except Exception:
        return None


def _groq_answer(query: str, retrieval: dict, local_answer: str) -> str | None:
    settings = get_settings()
    if not settings.groq_api_key:
        return None
    evidence_names = ", ".join(item["name"] for item in retrieval["evidence"][:10])
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.groq_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are CRO, a climate infrastructure GraphRAG assistant. Use only the supplied "
                            "analysis and evidence. Be specific to the user's query, mention uncertainty when "
                            "the sample data is not region-specific, and do not invent assets."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Query: {query}\nEvidence: {evidence_names}\nAnalysis:\n{local_answer}",
                    },
                ],
                "temperature": 0.25,
                "max_tokens": 700,
            },
            timeout=12,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def _detect_query_focus(graph, query: str, retrieval: dict) -> dict:
    text = query.lower()
    asset_aliases = {
        "port": ["port", "harbor", "harbour", "terminal", "mangaluru"],
        "road": ["road", "highway", "arterial", "transport", "evacuation"],
        "power": ["power", "grid", "substation", "electricity"],
        "healthcare": ["hospital", "healthcare", "clinic", "medical"],
        "water": ["water", "pump", "pumping", "drainage"],
        "housing": ["housing", "settlement", "low-income", "community", "retreat"],
    }
    hazard_aliases = {
        "sea_level_rise": ["sea-level", "sea level", "coastal", "inundation"],
        "flood": ["flood", "rainfall", "monsoon", "drainage"],
        "heatwave": ["heat", "heatwave", "temperature"],
        "storm_surge": ["cyclone", "storm", "surge"],
    }
    region_aliases = ["karnataka", "bengaluru", "bangalore", "mangaluru", "mangalore", "mysuru", "hubballi", "dharwad"]
    asset_terms = [asset_type for asset_type, aliases in asset_aliases.items() if any(alias in text for alias in aliases)]
    hazard_terms = [hazard_type for hazard_type, aliases in hazard_aliases.items() if any(alias in text for alias in aliases)]
    region_terms = [term for term in region_aliases if term in text]
    intent = _detect_intent(text)
    asset_ids = [
        node_id
        for node_id, attrs in graph.nodes(data=True)
        if attrs.get("label") == "Asset" and (not asset_terms or attrs.get("type") in asset_terms)
    ]
    retrieved_assets = [
        item["id"]
        for item in retrieval.get("evidence", [])
        if graph.has_node(item["id"]) and graph.nodes[item["id"]].get("label") == "Asset"
    ]
    return {
        "asset_terms": asset_terms,
        "hazard_terms": hazard_terms,
        "region_terms": region_terms,
        "intent": intent,
        "asset_ids": asset_ids,
        "retrieved_assets": retrieved_assets,
    }


def _adjust_risks_for_query(graph, risks: dict[str, float], focus: dict) -> dict[str, float]:
    if not focus["asset_terms"] and not focus["hazard_terms"]:
        return risks

    adjusted = {}
    focused_assets = set(focus["asset_ids"])
    for asset_id, risk in risks.items():
        multiplier = 1.0
        if focused_assets:
            multiplier *= 1.45 if asset_id in focused_assets else 0.72
        if focus["hazard_terms"]:
            hazard_exposure = 0.0
            for hazard_id, _, edge in graph.in_edges(asset_id, data=True):
                hazard = graph.nodes[hazard_id]
                if edge.get("type") == "IMPACTS" and hazard.get("type") in focus["hazard_terms"]:
                    hazard_exposure += edge.get("exposure", 0.0)
            multiplier *= 1.0 + min(hazard_exposure, 0.6)
            if hazard_exposure == 0:
                multiplier *= 0.8
        adjusted[asset_id] = round(min(risk * multiplier, 1.0), 4)
    return adjusted


def _asset_relevance(graph, retrieval: dict, focus: dict) -> dict[str, float]:
    asset_ids = [node_id for node_id, attrs in graph.nodes(data=True) if attrs.get("label") == "Asset"]
    focused_assets = set(focus["asset_ids"])
    retrieved_assets = set(focus["retrieved_assets"])
    relevance = {}
    for asset_id in asset_ids:
        score = 0.45
        if asset_id in focused_assets:
            score += 0.35
        if asset_id in retrieved_assets:
            score += 0.25
        if focus["hazard_terms"]:
            matching_exposure = any(
                edge.get("type") == "IMPACTS" and graph.nodes[source].get("type") in focus["hazard_terms"]
                for source, _, edge in graph.in_edges(asset_id, data=True)
            )
            score += 0.15 if matching_exposure else -0.1
        relevance[asset_id] = round(max(0.05, min(score, 1.0)), 4)
    return relevance


def _detect_intent(text: str) -> str:
    if any(term in text for term in ["counterfactual", "instead", "what if", "compare"]):
        return "counterfactual"
    if any(term in text for term in ["dependency", "cascade", "cascading", "fail", "failure", "propagation"]):
        return "dependency"
    if any(term in text for term in ["low-income", "vulnerable", "equity", "community", "housing"]):
        return "equity"
    if any(term in text for term in ["budget", "cost", "investment", "prioritize", "priority"]):
        return "investment"
    return "risk_assessment"
