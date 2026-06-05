import networkx as nx


def baseline_asset_risks(graph: nx.MultiDiGraph) -> dict[str, float]:
    risks: dict[str, float] = {}
    for node_id, attrs in graph.nodes(data=True):
        if attrs.get("label") != "Asset":
            continue
        direct = sum(
            edge.get("exposure", 0.0)
            for source, _, edge in graph.in_edges(node_id, data=True)
            if edge.get("type") == "IMPACTS"
        )
        history = sum(
            min(edge.get("damage_musd", 0.0) / max(attrs.get("replacement_cost_musd", 1), 1), 1.0)
            for source, _, edge in graph.in_edges(node_id, data=True)
            if edge.get("type") == "HISTORICAL_IMPACT"
        )
        vulnerability = sum(
            edge.get("vulnerability", 0.0) * 0.2
            for source, _, edge in graph.in_edges(node_id, data=True)
            if edge.get("type") == "LOCATED_NEAR"
        )
        risk = direct * attrs.get("criticality", 0.5) + history * 0.35 + vulnerability
        risks[node_id] = round(min(risk, 1.0), 4)
    return risks


def propagate_dependency_risk(graph: nx.MultiDiGraph, base_risks: dict[str, float]) -> dict[str, float]:
    propagated = dict(base_risks)
    for asset_id in base_risks:
        for upstream, _, edge in graph.in_edges(asset_id, data=True):
            if edge.get("type") == "DEPENDS_ON" and upstream in base_risks:
                propagated[asset_id] += base_risks[upstream] * edge.get("strength", 0.0) * 0.25
        for _, dependency, edge in graph.out_edges(asset_id, data=True):
            if edge.get("type") == "DEPENDS_ON" and dependency in base_risks:
                propagated[asset_id] += base_risks[dependency] * edge.get("strength", 0.0) * 0.15
    return {asset: round(min(score, 1.0), 4) for asset, score in propagated.items()}


def run_2050_scenario(graph: nx.MultiDiGraph) -> dict:
    base = baseline_asset_risks(graph)
    propagated = propagate_dependency_risk(graph, base)
    ranked = sorted(propagated.items(), key=lambda item: item[1], reverse=True)
    return {
        "scenario": "ssp245_2050",
        "base_risks": base,
        "propagated_risks": propagated,
        "ranked_assets": ranked,
    }

