from contextlib import contextmanager
from typing import Iterator

from neo4j import GraphDatabase

from cro.config import Settings, get_settings
from cro.graph.builder import build_demo_graph


class Neo4jGraphStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.driver = GraphDatabase.driver(
            self.settings.neo4j_uri,
            auth=(self.settings.neo4j_user, self.settings.neo4j_password),
        )

    @contextmanager
    def session(self) -> Iterator:
        session = self.driver.session()
        try:
            yield session
        finally:
            session.close()

    def close(self) -> None:
        self.driver.close()

    def upsert_demo_graph(self) -> None:
        graph = build_demo_graph()
        with self.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            for node_id, attrs in graph.nodes(data=True):
                label = attrs.get("label", "Entity")
                props = {k: v for k, v in attrs.items() if k != "label"}
                session.run(
                    f"MERGE (n:{label} {{id: $id}}) SET n += $props",
                    id=node_id,
                    props=props,
                )
            for source, target, attrs in graph.edges(data=True):
                rel_type = attrs.get("type", "RELATED_TO")
                props = {k: v for k, v in attrs.items() if k != "type"}
                session.run(
                    f"""
                    MATCH (a {{id: $source}})
                    MATCH (b {{id: $target}})
                    MERGE (a)-[r:{rel_type}]->(b)
                    SET r += $props
                    """,
                    source=source,
                    target=target,
                    props=props,
                )

