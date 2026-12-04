"""Build a single-keyword-set labeling rule."""
from typing import List
from .TreeRules import ABSTAIN, KeywordPredicate, LabelNode, PredicateNode, TreeRule


def keyword_labelling_func_builder(keywords: List[str], expected_label: int, is_good: bool=True, possible_labels=[-1, 0, 1]):
    cur_number = 1
    tree_size = 1
    r1 = PredicateNode(number=cur_number, pred=KeywordPredicate(keywords=keywords))
    cur_number += 1
    tree_size += 1
    r1_l = LabelNode(number=cur_number, label=ABSTAIN, pairs={k: [] for k in possible_labels}, used_predicates=set(keywords))
    tree_size += 1
    cur_number += 1
    r1_r = LabelNode(number=cur_number, label=expected_label, pairs={k: [] for k in possible_labels}, used_predicates=set(keywords))
    r1.right = r1_r
    r1.left = r1_l
    r1_l.parent = r1
    r1_r.parent = r1
    return TreeRule(rtype='lf', root=r1, size=tree_size, max_node_id=3, is_good=is_good, possible_labels=possible_labels)
