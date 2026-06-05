import math

import networkx as nx

from cro.ingestion.loaders import ClimateDataset, load_sample_dataset


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(a))


def build_demo_graph(dataset: ClimateDataset | None = None) -> nx.MultiDiGraph:
    data = dataset or load_sample_dataset()
    graph = nx.MultiDiGraph(region="Demo Coastal City")

    for row in data.assets.to_dict("records"):
        graph.add_node(row["asset_id"], label="Asset", text=f"{row['name']} {row['type']}", **row)

    for row in data.hazards.to_dict("records"):
        graph.add_node(row["hazard_id"], label="Hazard", text=f"{row['name']} {row['type']} {row['scenario']}", **row)
        for asset in data.assets.to_dict("records"):
            distance = haversine_km(row["latitude"], row["longitude"], asset["latitude"], asset["longitude"])
            if distance <= row["radius_km"]:
                exposure = max(0.0, 1 - distance / row["radius_km"]) * row["probability"] * row["intensity"]
                graph.add_edge(row["hazard_id"], asset["asset_id"], type="IMPACTS", exposure=round(exposure, 4))

    for row in data.dependencies.to_dict("records"):
        graph.add_edge(
            row["source_asset_id"],
            row["target_asset_id"],
            type="DEPENDS_ON",
            dependency_type=row["dependency_type"],
            strength=float(row["strength"]),
        )

    for row in data.policies.to_dict("records"):
        graph.add_node(row["policy_id"], label="Policy", text=f"{row['name']} {row['adaptation_type']}", **row)
        graph.add_edge(row["policy_id"], row["applies_to"], type="POLICY_APPLIES_TO", effectiveness=row["effectiveness"])

    for row in data.events.to_dict("records"):
        graph.add_node(row["event_id"], label="HistoricalEvent", text=f"{row['name']} {row['hazard_type']}", **row)
        graph.add_edge(row["event_id"], row["asset_id"], type="HISTORICAL_IMPACT", damage_musd=row["damage_musd"])

    for row in data.socioeconomics.to_dict("records"):
        graph.add_node(row["zone_id"], label="SocioEconomicZone", text=f"{row['name']} vulnerability", **row)
        nearest = min(
            data.assets.to_dict("records"),
            key=lambda asset: haversine_km(row["latitude"], row["longitude"], asset["latitude"], asset["longitude"]),
        )
        graph.add_edge(row["zone_id"], nearest["asset_id"], type="LOCATED_NEAR", vulnerability=row["vulnerability_index"])

    return graph

