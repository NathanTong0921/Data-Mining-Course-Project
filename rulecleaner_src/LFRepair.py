"""RuleCleaner's binary information-gain repair using weighted Gini impurity."""
from collections import deque
from itertools import product
from nltk.corpus import stopwords, words
from .TreeRules import ABSTAIN, HAM, SPAM, KeywordPredicate, LabelNode, PredicateNode

stop_words = set(stopwords.words("english"))
nltk_words_set = set(words.words())


def populate_violations(tree_rule, complaint):
    leaf_node = tree_rule.evaluate(complaint, 'node')
    if ABSTAIN not in leaf_node.pairs:
        leaf_node.pairs[ABSTAIN] = []
    leaf_node.pairs[complaint['expected_label']].append(complaint)
    return leaf_node


def redistribute_after_fix(tree_rule, node, the_fix):
    cur_number = tree_rule.max_node_id + 1
    possible_labels = tree_rule.possible_labels
    new_predicate_node = PredicateNode(number=cur_number, pred=KeywordPredicate(keywords=[the_fix]))
    new_predicate_node.is_added = True
    cur_number += 1
    new_predicate_node.left = LabelNode(number=cur_number, pairs={k: [] for k in possible_labels}, used_predicates=set([the_fix]))
    new_predicate_node.left.is_added = True
    cur_number += 1
    new_predicate_node.right = LabelNode(number=cur_number, pairs={k: [] for k in possible_labels}, used_predicates=set([the_fix]))
    new_predicate_node.right.is_added = True
    new_predicate_node.left.parent = new_predicate_node
    new_predicate_node.right.parent = new_predicate_node
    tree_rule.max_node_id = max(cur_number, tree_rule.max_node_id)
    if node.parent.left is node:
        node.parent.left = new_predicate_node
    else:
        node.parent.right = new_predicate_node
    new_predicate_node.parent = node.parent
    for k in possible_labels:
        for p in node.pairs[k]:
            if new_predicate_node.pred.evaluate(p):
                new_predicate_node.right.pairs[p['expected_label']].append(p)
                new_predicate_node.right.used_predicates.add(the_fix)
            else:
                new_predicate_node.left.pairs[p['expected_label']].append(p)
                new_predicate_node.left.used_predicates.add(the_fix)
    dominate_class_left = max(new_predicate_node.left.pairs, key=lambda k: len(new_predicate_node.left.pairs[k]))
    dominate_class_right = max(new_predicate_node.right.pairs, key=lambda k: len(new_predicate_node.right.pairs[k]))
    new_predicate_node.left.label = dominate_class_left
    new_predicate_node.right.label = dominate_class_right
    new_predicate_node.pairs = {k: [] for k in possible_labels}
    return new_predicate_node


def find_available_repair(first, second, used_predicates):
    """Return eligible candidate words in the authors' first-text, second-text order."""
    left, right = first.text.split(), second.text.split()
    left_only = dict.fromkeys(word for word in left if word not in right)
    right_only = dict.fromkeys(word for word in right if word not in left)
    return [word for word in (*left_only, *right_only) if len(word) > 1
            and word.lower() not in stop_words and word.lower() in nltk_words_set
            and word not in used_predicates]


def calculate_gini(node, the_fix):
    classes = list(node.pairs)
    candidate_new_pred_node = PredicateNode(number=1, pred=KeywordPredicate(keywords=[the_fix]))
    right_leaf_counts = {c: 0 for c in classes}
    left_leaf_counts = {c: 0 for c in classes}
    for k in classes:
        for p in node.pairs[k]:
            if candidate_new_pred_node.pred.evaluate(p):
                right_leaf_counts[k] += 1
            else:
                left_leaf_counts[k] += 1
    left_total_cnt = sum(left_leaf_counts.values())
    right_total_cnt = sum(right_leaf_counts.values())
    total_cnt = left_total_cnt + right_total_cnt

    def compute_gini(counts, total):
        if total == 0:
            return 0
        return total / total_cnt * (1 - sum(((counts[c] / total) ** 2 for c in classes)))
    L = compute_gini(left_leaf_counts, left_total_cnt)
    R = compute_gini(right_leaf_counts, right_total_cnt)
    gini_impurity = L + R
    return gini_impurity


def fix_violations(treerule, leaf_nodes):
    queue = deque([])
    for ln in leaf_nodes:
        queue.append(ln)
    while queue:
        node = queue.popleft()
        new_parent_node = None
        min_gini = 1
        best_fix = None
        node_lists = [node.pairs[SPAM], node.pairs[HAM], node.pairs[ABSTAIN]]
        if sum((bool(lst) for lst in node_lists)) >= 2:
            considered_fixes = set()
            for i in range(-1, len(node_lists) - 1):
                for j in range(i + 1, len(node_lists) - 1):
                    for pair in product(node_lists[i], node_lists[j]):
                        the_fixes = find_available_repair(pair[0], pair[1], node.used_predicates)
                        for f in the_fixes:
                            if f in considered_fixes:
                                continue
                            gini = calculate_gini(node, f)
                            considered_fixes.add(f)
                            if gini < min_gini:
                                min_gini = gini
                                best_fix = f
            if best_fix:
                new_parent_node = redistribute_after_fix(treerule, node, best_fix)
        elif node.pairs[SPAM]:
            if node.label != SPAM:
                node.label = SPAM
                node.is_reversed = True
                treerule.reversed_cnt += 1
                treerule.setsize(treerule.size + 2)
        elif node.pairs[HAM]:
            if node.label != HAM:
                node.label = HAM
                node.is_reversed = True
                treerule.reversed_cnt += 1
                treerule.setsize(treerule.size + 2)
        elif node.label != ABSTAIN:
            node.label = ABSTAIN
            node.is_reversed = True
            treerule.reversed_cnt += 1
            treerule.setsize(treerule.size + 2)
        if new_parent_node:
            still_inpure = False
            for k in [HAM, SPAM, ABSTAIN]:
                if still_inpure:
                    break
                for p in new_parent_node.left.pairs[k]:
                    if p['expected_label'] != new_parent_node.left.label:
                        queue.append(new_parent_node.left)
                        still_inpure = True
                        break
            still_inpure = False
            for k in [SPAM, HAM, ABSTAIN]:
                if still_inpure:
                    break
                for p in new_parent_node.right.pairs[k]:
                    if p['expected_label'] != new_parent_node.right.label:
                        queue.append(new_parent_node.right)
                        still_inpure = True
                        break
            treerule.setsize(treerule.size + 2)
            if treerule.size > 1000:
                raise RuntimeError('RuleCleaner tree exceeded its size limit')
    return treerule
