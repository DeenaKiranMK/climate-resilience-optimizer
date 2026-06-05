from collections import Counter
import re

import networkx as nx


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text: str) -> Counter:
    return Counter(token.lower() for token in TOKEN_RE.findall(text))


class GraphRAGRetriever:
    def __init__(self, graph: nx.MultiDiGraph) -> None:
        self.graph = graph
        self.index = {
            node_id: tokenize(" ".join(str(value) for value in attrs.values()))
            for node_id, attrs in graph.nodes(data=True)
        }

    def retrieve(self, query: str, top_k: int = 6, hops: int = 2) -> dict:
        q = tokenize(query)
        scored = []
        for node_id, tokens in self.index.items():
            score = sum(min(q[token], tokens[token]) for token in q)
            if score:
                scored.append((node_id, score))
        seeds = [node for node, _ in sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]]
        subgraph_nodes = set(seeds)
        for seed in seeds:
            frontier = {seed}
            for _ in range(hops):
                next_frontier = set()
                for node in frontier:
                    next_frontier.update(self.graph.predecessors(node))
                    next_frontier.update(self.graph.successors(node))
                subgraph_nodes.update(next_frontier)
                frontier = next_frontier
        evidence = []
        for node in subgraph_nodes:
            attrs = self.graph.nodes[node]
            evidence.append({"id": node, "label": attrs.get("label"), "name": attrs.get("name", node), "properties": attrs})
        return {"seeds": seeds, "evidence": evidence, "subgraph_nodes": list(subgraph_nodes)}

