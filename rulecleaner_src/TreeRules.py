"""Binary keyword trees used by the three RuleCleaner text tasks."""
from dataclasses import dataclass
from typing import List, Union

HAM, SPAM, ABSTAIN = 0, 1, -1


@dataclass
class Node:
    """
	node structure used in the tree rule
	"""
    number: int = 0
    left: 'Node' = None
    right: 'Node' = None
    parent: 'Node' = None
    is_added: bool = False
    is_reversed: bool = False


class Predicate:

    def __init__(self, instance: str):
        pass

    def evaluate(self):
        pass


class KeywordPredicate(Predicate):

    def __init__(self, keywords: List[str]):
        self.keywords = keywords
        self.pred_identifier = f"keyword_predicate-word-({','.join(self.keywords)})"

    def __repr__(self):
        return f"keyword_predicate-word-({','.join(self.keywords)})"

    def __str__(self):
        return f"keyword_predicate-word-({','.join(self.keywords)})"

    def evaluate(self, instance: str):
        return any((x in instance.text for x in self.keywords))


@dataclass
class PredicateNode(Node):
    pred: Predicate = None


@dataclass
class LabelNode(Node):
    label: int = ABSTAIN
    pairs: dict = None
    used_predicates: set = None


class TreeRule:
    rule_counter = 0

    def __init__(self, rtype: str, root: 'Node', size: int, max_node_id: int, is_good: bool=True, possible_labels: list=[-1, 0, 1]):
        self.rtype = rtype
        self.root = root
        self.size = size
        self.id = TreeRule.rule_counter
        self.max_node_id = max_node_id
        self.reversed_cnt = 0
        self.is_good = is_good
        self.possible_labels = possible_labels
        TreeRule.rule_counter += 1

    def setsize(self, new_size: int):
        self.size = new_size

    def evaluate(self, instance: Union[str, dict], ret='label'):
        """
		return the result given the sentence/ a pair of tuples

		ret: 'label'. 'node'
		"""
        cur_node = self.root
        used_predicates = []
        while cur_node:
            if isinstance(cur_node, LabelNode):
                for u in used_predicates:
                    cur_node.used_predicates.add(u)
                if ret == 'label':
                    return cur_node.label
                elif ret == 'node':
                    return cur_node
                else:
                    raise ValueError('Expected label or node')
            if cur_node.pred.evaluate(instance):
                used_predicates.append(cur_node.pred.pred_identifier)
                cur_node.right.parent = cur_node
                cur_node = cur_node.right
            else:
                cur_node.left.parent = cur_node
                cur_node = cur_node.left
