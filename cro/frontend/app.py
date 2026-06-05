import os

import folium
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from streamlit_folium import st_folium

from cro.agents.workflow import CROMultiAgentSystem
from cro.graph.builder import build_demo_graph
from cro.ml.scenario import run_2050_scenario

API_URL = os.getenv("CRO_API_URL", "http://localhost:8000")


st.set_page_config(page_title="Climate Resilience Optimizer", layout="wide")
st.title("Climate Resilience Optimizer")

graph = build_demo_graph()
scenario = run_2050_scenario(graph)

with st.sidebar:
    st.header("Scenario")
    budget = st.slider("Adaptation budget (M USD)", 50, 500, 250, 10)
    mode = st.radio("Execution mode", ["Local in-process", "FastAPI"], horizontal=False)

tab_chat, tab_map, tab_graph, tab_eval = st.tabs(["Decision Query", "Risk Map", "Dependency Graph", "Evaluation"])

with tab_chat:
    query = st.text_area(
        "Ask CRO",
        "What are the highest priority adaptations for port infrastructure under 2050 sea-level rise?",
        height=90,
    )
    if st.button("Run Analysis", type="primary"):
        with st.spinner("Running GraphRAG, scenario simulation, and optimization..."):
            if mode == "FastAPI":
                try:
                    result = requests.post(
                        f"{API_URL}/query",
                        json={"query": query, "budget_musd": budget},
                        timeout=30,
                    ).json()
                except Exception as exc:
                    st.error(f"FastAPI request failed: {exc}")
                    st.stop()
            else:
                result = CROMultiAgentSystem().run(query, budget)
        st.subheader("Executive Answer")
        st.write(result["answer"])
        st.subheader("Recommended Investment Plan")
        st.dataframe(pd.DataFrame(result["recommendations"]), use_container_width=True)

with tab_map:
    assets = []
    for node_id, attrs in graph.nodes(data=True):
        if attrs.get("label") == "Asset":
            assets.append(
                {
                    "asset_id": node_id,
                    "name": attrs["name"],
                    "type": attrs["type"],
                    "lat": attrs["latitude"],
                    "lon": attrs["longitude"],
                    "risk": scenario["propagated_risks"][node_id],
                }
            )
    asset_df = pd.DataFrame(assets)
    fmap = folium.Map(location=[asset_df.lat.mean(), asset_df.lon.mean()], zoom_start=12)
    for _, row in asset_df.iterrows():
        color = "red" if row.risk > 0.75 else "orange" if row.risk > 0.45 else "green"
        folium.CircleMarker(
            location=[row.lat, row.lon],
            radius=8 + row.risk * 12,
            color=color,
            fill=True,
            popup=f"{row['name']} risk={row.risk:.2f}",
        ).add_to(fmap)
    st_folium(fmap, height=520, use_container_width=True)
    st.plotly_chart(px.bar(asset_df.sort_values("risk", ascending=False), x="name", y="risk", color="type"), use_container_width=True)

with tab_graph:
    st.write("Infrastructure dependency graph")
    dot_lines = ["digraph dependencies {", "rankdir=LR;"]
    for node_id, attrs in graph.nodes(data=True):
        if attrs.get("label") == "Asset":
            dot_lines.append(f'"{node_id}" [label="{attrs["name"]}"];')
    for source, target, attrs in graph.edges(data=True):
        if attrs.get("type") == "DEPENDS_ON":
            dot_lines.append(f'"{source}" -> "{target}" [label="{attrs.get("dependency_type")}"];')
    dot_lines.append("}")
    st.graphviz_chart("\n".join(dot_lines))

with tab_eval:
    ranked = pd.DataFrame(scenario["ranked_assets"], columns=["asset_id", "propagated_risk"])
    ranked["asset_name"] = ranked.asset_id.map(lambda asset_id: graph.nodes[asset_id]["name"])
    st.metric("Evidence nodes", graph.number_of_nodes())
    st.metric("Dependency edges", sum(1 for _, _, edge in graph.edges(data=True) if edge.get("type") == "DEPENDS_ON"))
    st.dataframe(ranked, use_container_width=True)
    st.info("Demo evals track faithfulness by evidence coverage, novelty by dependency-only findings, and optimization utility by risk-reduction per dollar.")
