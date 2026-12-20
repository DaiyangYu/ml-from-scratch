"""Recall@K 与 NDCG@K。要求见同目录下的 README.md。"""

import math


def recall_at_k(ranked_items, relevant_items, k):
    relevant = set(relevant_items)
    top_k = ranked_items[:k]
    hits_num = sum(1 for item in top_k if item in relevant)
    return hits_num/(len(relevant))


def ndcg_at_k(ranked_items, relevant_items, k):
    relevant = set(relevant_items)
    top_k = ranked_items[:k]
    dcg = sum(1.0/math.log2(2+rank) for rank,item in enumerate(top_k) if item in relevant)
    ideal_hits = min(k,len(relevant))
    idcg = sum(1.0/math.log2(2+rank) for rank in range(ideal_hits))
    return dcg / idcg
