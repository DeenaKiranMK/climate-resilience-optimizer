from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from cro.agents.workflow import CROMultiAgentSystem
from cro.config import get_settings
from cro.graph.builder import build_demo_graph
from cro.ml.scenario import run_2050_scenario

app = FastAPI(title="Climate Resilience Optimizer API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
agent_system = CROMultiAgentSystem()


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)
    budget_musd: float = Field(default=250, ge=1)


def verify_token(x_api_token: str | None = Header(default=None)) -> None:
    expected = get_settings().api_token
    if x_api_token is not None and x_api_token != expected:
        raise HTTPException(status_code=401, detail="Invalid API token")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "region": get_settings().region}


@app.post("/query", dependencies=[Depends(verify_token)])
def query(request: QueryRequest) -> dict:
    return agent_system.run(request.query, request.budget_musd)


@app.get("/scenario/2050")
def scenario_2050() -> dict:
    return run_2050_scenario(build_demo_graph())


@app.get("/graph")
def graph() -> dict:
    kg = build_demo_graph()
    nodes = [{"id": node_id, **attrs} for node_id, attrs in kg.nodes(data=True)]
    edges = [{"source": s, "target": t, **attrs} for s, t, attrs in kg.edges(data=True)]
    return {"nodes": nodes, "edges": edges}

