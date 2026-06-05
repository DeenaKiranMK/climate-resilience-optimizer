from ortools.linear_solver import pywraplp
import networkx as nx

from cro.graph.models import Recommendation


def optimize_adaptation_plan(
    graph: nx.MultiDiGraph,
    risks: dict[str, float],
    budget_musd: float = 250,
    relevance: dict[str, float] | None = None,
) -> list[Recommendation]:
    relevance = relevance or {}
    policies = []
    for policy_id, attrs in graph.nodes(data=True):
        if attrs.get("label") != "Policy":
            continue
        target = attrs["applies_to"]
        asset = graph.nodes[target]
        relevance_boost = 0.35 + relevance.get(target, 0.65)
        value = (
            risks.get(target, 0.0)
            * attrs["effectiveness"]
            * asset["criticality"]
            * asset["population_served"]
            * relevance_boost
            / 100000
        )
        policies.append((policy_id, target, attrs, asset, value))

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        return _greedy_plan(policies, risks, budget_musd)

    choices = {policy_id: solver.BoolVar(policy_id) for policy_id, *_ in policies}
    solver.Add(sum(attrs["max_budget_musd"] * choices[policy_id] for policy_id, _, attrs, _, _ in policies) <= budget_musd)
    solver.Maximize(sum(value * choices[policy_id] for policy_id, _, _, _, value in policies))
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return _greedy_plan(policies, risks, budget_musd)

    return [
        Recommendation(
            asset_id=asset_id,
            asset_name=asset["name"],
            policy_id=policy_id,
            adaptation=attrs["name"],
            investment_musd=float(attrs["max_budget_musd"]),
            expected_risk_reduction=round(risks.get(asset_id, 0) * attrs["effectiveness"], 4),
            explanation=(
                f"Selected because {asset['name']} has query-adjusted risk {risks.get(asset_id, 0):.2f}, "
                f"query relevance {relevance.get(asset_id, 0.65):.2f}, criticality {asset['criticality']:.2f}, "
                f"and adaptation effectiveness {attrs['effectiveness']:.2f}."
            ),
        )
        for policy_id, asset_id, attrs, asset, _ in policies
        if choices[policy_id].solution_value() > 0.5
    ]


def _greedy_plan(policies, risks: dict[str, float], budget_musd: float) -> list[Recommendation]:
    remaining = budget_musd
    selected = []
    for policy_id, asset_id, attrs, asset, value in sorted(policies, key=lambda item: item[-1] / item[2]["max_budget_musd"], reverse=True):
        cost = float(attrs["max_budget_musd"])
        if cost <= remaining:
            remaining -= cost
            selected.append(
                Recommendation(
                    asset_id=asset_id,
                    asset_name=asset["name"],
                    policy_id=policy_id,
                    adaptation=attrs["name"],
                    investment_musd=cost,
                    expected_risk_reduction=round(risks.get(asset_id, 0) * attrs["effectiveness"], 4),
                    explanation=f"Greedy fallback selected high value-per-dollar adaptation for {asset['name']}.",
                )
            )
    return selected
