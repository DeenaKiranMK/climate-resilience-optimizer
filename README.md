# Climate Resilience Optimizer

Agentic GraphRAG MVP for regional infrastructure adaptation under climate risk. It is designed to run fully locally with free and open-source tools, while still being useful in demo mode without Neo4j or Ollama.

## What It Does

- Loads sample regional infrastructure, hazard, dependency, policy, and socioeconomic data.
- Builds a knowledge graph of assets, climate hazards, dependencies, historical impacts, and policies.
- Runs hybrid retrieval with vector-style lexical matching plus graph traversal.
- Simulates 2050 climate-risk scenarios and dependency risk propagation.
- Optimizes adaptation investments under a budget using OR-Tools.
- Serves a FastAPI backend and Streamlit dashboard with maps, graph views, chat, scenarios, and evaluation metrics.

## Architecture

```mermaid
flowchart LR
    A["Public / Sample Data"] --> B["Ingestion Pipeline"]
    B --> C["Knowledge Graph"]
    B --> D["Local Vector Index"]
    C --> E["GraphRAG Retriever"]
    D --> E
    E --> F["LangGraph Agent Team"]
    F --> G["FastAPI"]
    G --> H["Streamlit Dashboard"]
    F --> I["Optimization + Forecasting + XAI"]
    I --> G
```

## Folder Structure

```text
cro/
  agents/        LangGraph-style multi-agent orchestration
  backend/       FastAPI application
  data/sample/   Sample coastal-city datasets
  evals/         Retrieval and recommendation evaluation
  frontend/      Streamlit dashboard
  graph/         Knowledge graph models and Neo4j adapter
  ingestion/     Dataset loaders
  ml/            Scenario forecasting and explainability
  optimization/  Budget allocation model
  rag/           GraphRAG retrieval and answer synthesis
docker/          Dockerfiles
tests/           Smoke tests
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
copy .env.example .env
python -m cro.ingestion.bootstrap
uvicorn cro.backend.main:app --reload --port 8000
```

In a second terminal:

```bash
streamlit run cro/frontend/app.py
```

Open the dashboard at `http://localhost:8501`.

## Optional Local LLM

Install Ollama, then run:

```bash
ollama pull llama3.2
ollama serve
```

The project calls the OpenAI-compatible Ollama API at `http://localhost:11434`. If Ollama is unavailable, responses fall back to deterministic explainable summaries.

## Optional Groq LLM

Groq can be used instead of Ollama for faster cloud LLM responses. Add these values to `.env`:

```env
CRO_LLM_PROVIDER=groq
CRO_GROQ_API_KEY=your_groq_api_key_here
CRO_GROQ_MODEL=llama-3.1-8b-instant
```

Restart the FastAPI and Streamlit processes after changing `.env`. The optimizer and risk model still run locally; Groq is only used to turn the evidence-backed analysis into a cleaner executive response.

## Docker Compose

```bash
docker compose up --build
```

Services:

- FastAPI: `http://localhost:8000`
- Streamlit: `http://localhost:8501`
- Neo4j: `http://localhost:7474`
- MLflow: `http://localhost:5000`

Set `CRO_USE_NEO4J=true` in `.env` after Neo4j is running.

## Example Query

> What are the highest priority adaptations for port infrastructure under 2050 sea-level rise?

The system decomposes the question, retrieves related hazards and dependencies, simulates risk propagation, solves a constrained investment plan, and returns recommendations with evidence and trade-offs.

## Dynamic Query Behavior

CRO detects query focus from the user question, including asset types, hazards, Karnataka place names, dependency/counterfactual/equity intent, and retrieved graph evidence. Those signals adjust asset relevance and query-adjusted risk before the optimization step, so different questions produce different ranked plans and explanations.

## Why GraphRAG Over Vanilla RAG

Vanilla RAG retrieves semantically similar chunks. CRO also reasons over dependencies such as `Port -> Power Substation -> Hospital District`, so it can surface cascading failures and counterfactual adaptation value that would be missed by chunk retrieval alone.

## Free Data Expansion Ideas

- OpenStreetMap infrastructure extracts.
- NOAA sea-level and storm event datasets.
- NASA POWER climate indicators.
- World Bank socioeconomic indicators.
- Sentinel imagery via open APIs or Google Earth Engine for education/research.
