from cro.graph.builder import build_demo_graph


def main() -> None:
    graph = build_demo_graph()
    print(f"Loaded CRO demo graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges.")


if __name__ == "__main__":
    main()

