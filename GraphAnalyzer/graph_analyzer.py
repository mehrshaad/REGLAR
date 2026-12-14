import config
from config import GRAPH_MAP

from .utils import *


class GraphAnalyzer:
    """
    A singleton class that loads the graph only once, no matter how many times it's instantiated.
    """

    _graph = None  # Class variable - shared across all instances
    _loaded = False

    def __init__(self, dataset: str):
        """
        Initialize the analyzer. Graph is loaded only on first call.
        """
        if not GraphAnalyzer._loaded:
            try:
                cprint(
                    f"Loading graph from {GRAPH_MAP['graph_path'](dataset)}...",
                    'cyan')
                st = time()
                with open(GRAPH_MAP['graph_path'](dataset), 'rb') as f:
                    GraphAnalyzer._graph = pickle.load(f)
                GraphAnalyzer._loaded = True
                cprint(
                    f"Graph loaded: {int(GraphAnalyzer._graph.number_of_nodes()):,} nodes, {int(GraphAnalyzer._graph.number_of_edges()):,} edges in {time() - st:.2f} seconds.",
                    'light_green')
            except FileNotFoundError:
                cprint(
                    f"Graph not found at {GRAPH_MAP['graph_path'](dataset)}",
                    'yellow')
                cprint("Creating graph...", 'cyan')
                create_graph(dataset=dataset)
                st = time()
                with open(GRAPH_MAP['graph_path'](dataset), 'rb') as f:
                    GraphAnalyzer._graph = pickle.load(f)
                GraphAnalyzer._loaded = True
                cprint(
                    f"Graph loaded: {int(GraphAnalyzer._graph.number_of_nodes()):,} nodes, {int(GraphAnalyzer._graph.number_of_edges()):,} edges in {time() - st:.2f} seconds.",
                    'light_green')

        else:
            cprint("Graph already loaded, reusing existing instance.", 'cyan')

    def analyze(self, entities: list):
        # TODO:
        if len(entities) == 1:
            return self.HANDLE_ONE_NODE_INPUT_TEMP(entities[0])
        elif len(entities) == 2:
            return self.get_shortest_path(source=entities[0],
                                          target=entities[1])
        # TODO:
        elif len(entities) >= 3:
            return self.HANDLE_ONE_NODE_INPUT_TEMP(entities[0])

    def get_shortest_path(self, source: str,
                          target: str) -> Optional[List[str]]:
        """
        Find the shortest path between two entities.

        Args:
            source: Starting entity
            target: Target entity

        Returns:
            List of nodes in the shortest path, or None if no path exists
        """
        source = source.lower().strip()
        target = target.lower().strip()
        # Check if both nodes exist
        if source not in GraphAnalyzer._graph:
            if config.PRINT_UPDATES:
                cprint(f"Warning: '{source}' not found in graph", 'yellow')
            return [source, target]

        if target not in GraphAnalyzer._graph:
            if config.PRINT_UPDATES:
                cprint(f"Warning: '{target}' not found in graph", 'yellow')
            return [source, target]

        try:
            path = nx.shortest_path(GraphAnalyzer._graph,
                                    source=source,
                                    target=target)
            return path
        except nx.NetworkXNoPath:
            if config.PRINT_UPDATES:
                cprint(f"No path exists between '{source}' and '{target}'",
                       'yellow')
            return [source, target]

    # TODO: Handle 3-node input graphs
    def HANDLE_ONE_NODE_INPUT_TEMP(self, source: str):
        return [source]

    # TODO: 1-node input graph (searches through the neighbours)
    def HANDLE_THREE_NODE_INPUT_TEMP(self, source1: str, source2: str,
                                     source3: str):
        return [source1, source2, source3]
