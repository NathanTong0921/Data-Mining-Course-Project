"""Initial rules from the authors' SMS, AG News and IMDb experiments."""
from .TreeRules import ABSTAIN, HAM, SPAM, KeywordPredicate, LabelNode, PredicateNode, TreeRule
from .lfs_tree import keyword_labelling_func_builder


def gen_spam_funcs():
    TreeRule.rule_counter = 0
    f1 = keyword_labelling_func_builder(['lor', 'going', 'da'], HAM)
    f2 = keyword_labelling_func_builder(['txt', 'www', 'free'], SPAM)
    f3 = keyword_labelling_func_builder(['ok'], HAM)
    f4 = keyword_labelling_func_builder(['sorry'], HAM)
    f5 = keyword_labelling_func_builder(['love'], HAM)
    f6 = keyword_labelling_func_builder(['lt'], HAM)
    f7 = keyword_labelling_func_builder(['good'], HAM)
    f8 = keyword_labelling_func_builder(['oh', 'come'], HAM)
    f9 = keyword_labelling_func_builder(['did'], HAM)
    f10 = keyword_labelling_func_builder(['number', 'dont', 'just', 'new', 'day'], HAM)
    f11 = keyword_labelling_func_builder(['don'], HAM)
    f12 = keyword_labelling_func_builder(['ll', 'home', 'later', 'need'], HAM)
    f13 = keyword_labelling_func_builder(['know'], HAM)
    f14 = keyword_labelling_func_builder(['time'], HAM)
    f15 = keyword_labelling_func_builder(['hey', 'hi'], HAM)
    f16 = keyword_labelling_func_builder(['like'], HAM)
    f17 = keyword_labelling_func_builder(['got'], HAM)
    spam_funcs = [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17]
    return spam_funcs


def gen_agnews_funcs():
    TreeRule.rule_counter = 0
    f1 = keyword_labelling_func_builder(['space', 'microsoft', 'announced', 'software', 'users', 'windows'], HAM)
    f2 = keyword_labelling_func_builder(['oil'], SPAM)
    f3 = keyword_labelling_func_builder(['york'], SPAM)
    f4 = keyword_labelling_func_builder(['aspx'], SPAM)
    f5 = keyword_labelling_func_builder(['music', 'internet', 'web', 'service', 'online', 'quot', 'security'], HAM)
    f6 = keyword_labelling_func_builder(['economy', 'prices', 'bank'], SPAM)
    f7 = keyword_labelling_func_builder(['quarter', 'profit', 'percent', 'sales', 'growth', 'earnings'], SPAM)
    f8 = keyword_labelling_func_builder(['ibm', 'wireless'], HAM)
    f9 = keyword_labelling_func_builder(['dollar', 'investors', 'federal', 'government'], SPAM)
    agnews_funcs = [f1, f2, f3, f4, f5, f6, f7, f8, f9]
    return agnews_funcs


def gen_imdb_funcs():
    TreeRule.rule_counter = 0
    cur_number = 1
    tree_size = 1
    f1 = keyword_labelling_func_builder(['waste', 'worst'], HAM)
    f2_root = PredicateNode(number=cur_number, pred=KeywordPredicate(keywords=['movie']))
    cur_number += 1
    tree_size += 1
    f2_root_left = LabelNode(number=cur_number, label=ABSTAIN, pairs={ABSTAIN: [], SPAM: [], HAM: []}, used_predicates=set([]))
    cur_number += 1
    tree_size += 1
    f2_root_right = PredicateNode(number=cur_number, pred=KeywordPredicate(keywords=['waste', 'bad', 'stupid', 'crap']))
    cur_number += 1
    tree_size += 1
    f2_root_right_left_leaf = LabelNode(number=cur_number, label=ABSTAIN, pairs={ABSTAIN: [], SPAM: [], HAM: []}, used_predicates=set([]))
    cur_number += 1
    tree_size += 1
    f2_root_right_right_leaf = LabelNode(number=cur_number, label=HAM, pairs={ABSTAIN: [], SPAM: [], HAM: []}, used_predicates=set([]))
    f2_root.left = f2_root_left
    f2_root_left.parent = f2_root
    f2_root.right = f2_root_right
    f2_root_right.parent = f2_root
    f2_root_right.left = f2_root_right_left_leaf
    f2_root_right_left_leaf.parent = f2_root_right
    f2_root_right.right = f2_root_right_right_leaf
    f2_root_right_right_leaf.parent = f2_root_right
    f2 = TreeRule(rtype='lf', root=f2_root, size=tree_size, max_node_id=cur_number, is_good=True)
    cur_number = 1
    tree_size = 1
    f3_root = PredicateNode(number=cur_number, pred=KeywordPredicate(keywords=['movie']))
    cur_number += 1
    tree_size += 1
    f3_root_left = LabelNode(number=cur_number, label=ABSTAIN, pairs={ABSTAIN: [], SPAM: [], HAM: []}, used_predicates=set([]))
    cur_number += 1
    tree_size += 1
    f3_root_right = PredicateNode(number=cur_number, pred=KeywordPredicate(keywords=['horrible']))
    cur_number += 1
    tree_size += 1
    f3_root_right_left_leaf = LabelNode(number=cur_number, label=ABSTAIN, pairs={ABSTAIN: [], SPAM: [], HAM: []}, used_predicates=set([]))
    cur_number += 1
    tree_size += 1
    f3_root_right_right_leaf = LabelNode(number=cur_number, label=HAM, pairs={ABSTAIN: [], SPAM: [], HAM: []}, used_predicates=set([]))
    f3_root.left = f3_root_left
    f3_root_left.parent = f3_root
    f3_root.right = f3_root_right
    f3_root_right.parent = f3_root
    f3_root_right.left = f3_root_right_left_leaf
    f3_root_right_left_leaf.parent = f3_root_right
    f3_root_right.right = f3_root_right_right_leaf
    f3_root_right_right_leaf.parent = f3_root_right
    f3 = TreeRule(rtype='lf', root=f3_root, size=tree_size, max_node_id=cur_number, is_good=True)
    f4 = keyword_labelling_func_builder(['wonderful', 'excellent', 'superb'], SPAM)
    f5 = keyword_labelling_func_builder(['loved'], SPAM)
    f6 = keyword_labelling_func_builder(['crap', 'awful', 'lame'], HAM)
    f7 = keyword_labelling_func_builder(['avoid'], HAM)
    imdb_funcs = [f1, f2, f3, f4, f5, f6, f7]
    return imdb_funcs
