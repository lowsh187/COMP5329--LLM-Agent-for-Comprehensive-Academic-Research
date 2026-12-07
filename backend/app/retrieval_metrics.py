"""Offline metrics require judged documents; scores alone are not relevance labels."""

import math


def evaluate(retrieved, grades, k=5):
    if k <= 0 or len(set(retrieved)) != len(retrieved):
        raise ValueError("K must be positive and retrieved IDs unique")
    if any(doc not in grades for doc in retrieved):
        raise ValueError("All returned documents must be judged")
    if any(type(grade) is not int or not 0 <= grade <= 3 for grade in grades.values()):
        raise ValueError("Grades must be integers from 0 to 3")
    positives = {doc for doc, grade in grades.items() if grade >= 2}
    top = retrieved[:k]
    hits = sum(doc in positives for doc in top)
    dcg = sum((2**grades[doc]-1)/math.log2(index+2) for index, doc in enumerate(top))
    ideal = sum((2**grade-1)/math.log2(index+2) for index, grade in enumerate(sorted(grades.values(), reverse=True)[:k]))
    return {f"precision@{k}": hits/k, f"recall@{k}": hits/len(positives) if positives else None,
            f"ndcg@{k}": dcg/ideal if ideal else None,
            f"fill_rate@{k}": len(top)/k,
            "reference": "judged candidate pool, not the whole literature"}
