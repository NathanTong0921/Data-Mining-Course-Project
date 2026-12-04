"""Export an original or fitted keyword rule as a PNG."""
import argparse
from pathlib import Path
import pickle

from project.adapter import build_rules
from rulecleaner_src.TreeRules import LabelNode


def main():
    import pydot
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", choices=["sms", "agnews", "imdb"])
    source.add_argument("--rules", type=Path, help="effective_rules.pkl from your own experiment")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rules:
        with args.rules.open("rb") as stream:
            rules = pickle.load(stream)
    else:
        rules = build_rules(args.dataset)
    if not 0 <= args.index < len(rules):
        parser.error(f"Rule index must be between 0 and {len(rules) - 1}")
    graph = pydot.Dot(graph_type="digraph")
    nodes = [rules[args.index].root]
    while nodes:
        node = nodes.pop()
        key = str(node.number)
        if isinstance(node, LabelNode):
            label = "abstain" if node.label == -1 else f"class {node.label}"
            graph.add_node(pydot.Node(key, label=label, shape="ellipse"))
        else:
            graph.add_node(pydot.Node(key, label=str(node.pred), shape="box"))
            for answer, child in (("no", node.left), ("yes", node.right)):
                graph.add_edge(pydot.Edge(key, str(child.number), label=answer))
                nodes.append(child)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    graph.write_png(str(args.output))


if __name__ == "__main__":
    main()
