from cro.agents.workflow import CROMultiAgentSystem
from cro.graph.builder import build_demo_graph
from cro.ml.scenario import run_2050_scenario


def test_graph_builds():
    graph = build_demo_graph()
    assert graph.number_of_nodes() >= 10
    assert graph.number_of_edges() >= 10


def test_scenario_ranks_assets():
    scenario = run_2050_scenario(build_demo_graph())
    assert scenario["ranked_assets"]
    assert scenario["ranked_assets"][0][1] >= 0


def test_agent_answers():
    result = CROMultiAgentSystem().run("priority adaptations for port under sea level rise", 250)
    assert "answer" in result
    assert result["recommendations"]

