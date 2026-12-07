"""Deterministic, gap-specific gates and bounded indexing; scores are uncalibrated heuristics."""
import math
import re
from collections import Counter

from app.rag import terms_for, relevance

VERSION = 'gap-coverage-index-v2'
GENERIC = set('ai ml artificial intelligence machine learning model models system systems framework frameworks approach approaches paper papers study studies research application applications data using based against common shared across available various'.split())


def tokens(text):
    def stem(word):
        for prefix in ('poison', 'evas', 'adversari', 'detect', 'evaluat', 'compar', 'benchmark', 'replicat', 'reproduc', 'calibrat'):
            if word.startswith(prefix):
                return prefix
        return word[:-1] if len(word)>4 and word.endswith('s') else word
    return {stem(t) for t in terms_for(text) if t not in GENERIC and len(t)>1}


def gap_rows(papers, original_query, queries, purpose):
    texts = [tokens(p.title + ' ' + (p.abstract or '')) for p in papers]
    counts = Counter(t for words in texts for t in words)
    results = []
    for paper, words in zip(papers, texts, strict=True):
        title = tokens(paper.title)
        coverage, matched = [], []
        for query in queries:
            focus = tokens(query)
            weights = {t: 1 + math.log((len(papers)+1)/(counts[t]+1)) for t in focus}
            hits = focus & words
            score = sum(weights[t] for t in hits)/max(1, sum(weights.values()))
            threat = focus & {'poison', 'evas', 'adversari'}
            facet_ok = not threat or bool(words & {'poison', 'evas', 'adversari'})
            comparison_ok = purpose != 'missing_comparison' or not (focus & {'compar','benchmark','evaluat','replicat','reproduc'}) or bool(words & {'compar','benchmark','evaluat','replicat','reproduc'})
            strong = len(hits) >= min(3,len(focus)) and score >= .4 and facet_ok and comparison_ok
            coverage.append(round(score,6))
            matched.append(strong)
        topic_ok = relevance(paper, original_query)[0]
        results.append({'paper':paper, 'topic_eligible':topic_ok, 'query_coverage':coverage,
                        'matched_queries':[i for i, hit in enumerate(matched) if hit],
                        'gap_eligible':topic_ok and any(matched),
                        'gap_score':max(coverage,default=0)+.05*max((len(title & tokens(q))/max(1,len(tokens(q))) for q in queries),default=0)})
    return sorted(results,key=lambda row:(-row['gap_eligible'],-row['gap_score'],row['paper'].title.casefold(),row['paper'].url))


def sufficient(rows, query_count):
    qualified = [r for r in rows if r['gap_eligible']]
    covered = {q for r in qualified for q in r['matched_queries']}
    return len(qualified)>=2 and len(covered)==query_count


def index_text(paper, queries, max_bytes=700):
    """Keep source abstracts intact; only the embedding input is a labeled, bounded excerpt."""
    focus = set().union(*(tokens(q) for q in queries))
    sentences = re.split(r'(?<=[.!?])\s+|\n+', paper.abstract or '')
    ordered = sorted(enumerate(sentences), key=lambda item:(-len(tokens(item[1]) & focus),item[0]))
    excerpt = ' '.join(sentence for _,sentence in ordered)
    title = paper.title.encode()[:220].decode('utf-8',errors='ignore')
    header = 'Title: '+title+'\nEvidence index excerpt: '
    remaining = max(0,max_bytes-len(header.encode()))
    return header+excerpt.encode()[:remaining].decode('utf-8',errors='ignore')
