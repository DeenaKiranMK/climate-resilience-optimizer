from typing import TypedDict

try:
    from langgraph.graph import END, StateGraph
except Exception:  # pragma: no cover
    END = None
    StateGraph = None

from cro.graph.builder import build_demo_graph
from cro.rag.retriever import GraphRAGRetriever
from cro.rag.synthesizer import synthesize_answer


class CROState(TypedDict, total=False):
    query: str
    budget_musd: float
    retrieval: dict
    result: dict


class CROMultiAgentSystem:
    def __init__(self) -> None:
        self.graph = build_demo_graph()
        self.retriever = GraphRAGRetriever(self.graph)
        self.workflow = self._build_workflow()

    def run(self, query: str, budget_musd: float = 250) -> dict:
        state = {"query": query, "budget_musd": budget_musd}
        if self.workflow is None:
            retrieval = self.retriever.retrieve(query)
            return synthesize_answer(self.graph, query, retrieval, budget_musd)
        output = self.workflow.invoke(state)
        return output["result"]

    def _build_workflow(self):
        if StateGraph is None:
            return None

        def query_router(state: CROState) -> CROState:
            return state

        def graph_retriever(state: CROState) -> CROState:
            state["retrieval"] = self.retriever.retrieve(state["query"])
            return state

        def simulator_optimizer_explainer(state: CROState) -> CROState:
            state["result"] = synthesize_answer(
                self.graph,
                state["query"],
                state["retrieval"],
                state.get("budget_musd", 250),
            )
            return state

        workflow = StateGraph(CROState)
        workflow.add_node("query_router", query_router)
        workflow.add_node("graph_retriever", graph_retriever)
        workflow.add_node("simulator_optimizer_explainer", simulator_optimizer_explainer)
        workflow.set_entry_point("query_router")
        workflow.add_edge("query_router", "graph_retriever")
        workflow.add_edge("graph_retriever", "simulator_optimizer_explainer")
        workflow.add_edge("simulator_optimizer_explainer", END)
        return workflow.compile()

