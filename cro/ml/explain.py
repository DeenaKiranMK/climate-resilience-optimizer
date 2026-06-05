import networkx as nx


def explain_asset_risk(graph: nx.MultiDiGraph, asset_id: str) -> list[str]:
    factors: list[str] = []
    asset = graph.nodes[asset_id]
    for source, _, edge in graph.in_edges(asset_id, data=True):
        source_node = graph.nodes[source]
        if edge.get("type") == "IMPACTS":
            factors.append(f"{source_node.get('name')} exposure={edge.get('exposure', 0):.2f}")
        if edge.get("type") == "HISTORICAL_IMPACT":
            factors.append(f"Historical event {source_node.get('name')} caused ${edge.get('damage_musd')}M damage")
        if edge.get("type") == "LOCATED_NEAR":
            factors.append(f"Nearby vulnerable zone index={edge.get('vulnerability')}")
    for _, target, edge in graph.out_edges(asset_id, data=True):
        if edge.get("type") == "DEPENDS_ON":
            factors.append(f"Depends on {graph.nodes[target].get('name')} ({edge.get('dependency_type')})")
    if not factors:
        factors.append(f"{asset.get('name')} has no high-confidence explanatory factors in the demo graph")
    return factors

