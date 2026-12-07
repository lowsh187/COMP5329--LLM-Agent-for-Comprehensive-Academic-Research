"""Deterministic, gap-specific gates and bounded indexing; scores are uncalibrated heuristics."""
import math
import re
from collections import Counter

from app.rag import terms_for, relevance

VERSION = 'gap-coverage-index-v3'
INDEX_VERSION = 'gap-coverage-index-v2'
GENERIC = set('ai ml artificial intelligence machine learning model models system systems framework frameworks approach approaches paper papers study studies research application applications data using based against common shared across available various'.split())
ROLE_PATTERNS = {
    "prevention": re.compile(r"\b(?:prevent|detect|defen[cd]|mitigat|protect|screen)\w*\b", re.I),
    "generation": re.compile(r"\b(?:generat|construct|synthesi|creat)\w*\b", re.I),
}
BACKGROUND = re.compile(r"\b(?:survey|review|overview|taxonomy)\b", re.I)
FACETS = {"poison", "evas", "adversari"}


def tokens(text):
    def stem(word):
        for prefix in ('poison', 'evas', 'adversari', 'detect', 'evaluat', 'compar', 'benchmark', 'replicat', 'reproduc', 'calibrat'):
            if word.startswith(prefix):
                return prefix
        return word[:-1] if len(word)>4 and word.endswith('s') else word
    return {stem(t) for t in terms_for(text) if t not in GENERIC and len(t)>1}


def gap_rows(papers, original_query, queries, purpose, *, evidence_gap=""):
    texts = [tokens(p.title + ' ' + (p.abstract or '')) for p in papers]
    counts = Counter(t for words in texts for t in words)
    gap_roles = {role for role, pattern in ROLE_PATTERNS.items() if pattern.search(evidence_gap)}
    results = []
    for paper, words in zip(papers, texts, strict=True):
        title = tokens(paper.title)
        title_roles = {role for role, pattern in ROLE_PATTERNS.items() if pattern.search(paper.title)}
        source_roles = title_roles or {role for role, pattern in ROLE_PATTERNS.items() if pattern.search(paper.abstract or "")}
        coverage, matched, direct, decisions = [], [], [], []
        for query in queries:
            focus = tokens(query)
            weights = {t: 1 + math.log((len(papers)+1)/(counts[t]+1)) for t in focus}
            hits = focus & words
            score = sum(weights[t] for t in hits)/max(1, sum(weights.values()))
            threat = focus & FACETS
            facet_ok = not threat or bool(words & threat)
            comparison_ok = purpose != 'missing_comparison' or not (focus & {'compar','benchmark','evaluat','replicat','reproduc'}) or bool(words & {'compar','benchmark','evaluat','replicat','reproduc'})
            strong = len(hits) >= min(3,len(focus)) and score >= .4 and facet_ok and comparison_ok
            requested = {role for role, pattern in ROLE_PATTERNS.items() if pattern.search(query)} or gap_roles
            if not strong:
                decision = "weak_lexical_match"
            elif len(requested) == 1 and not requested <= source_roles:
                decision = "direction_mismatch" if source_roles else "direction_unconfirmed"
            elif len(requested) == 1 and source_roles - requested:
                decision = "direction_ambiguous"
            elif BACKGROUND.search(paper.title) and not BACKGROUND.search(query):
                decision = "background_only"
            elif not threat <= words:
                decision = "partial_facet_match"
            else:
                decision = "direct_match"
            coverage.append(round(score,6))
            matched.append(strong)
            direct.append(decision == "direct_match")
            decisions.append(decision)
        topic_ok = relevance(paper, original_query)[0]
        results.append({'paper':paper, 'topic_eligible':topic_ok, 'query_coverage':coverage,
                        'matched_queries':[i for i, hit in enumerate(matched) if hit],
                        'direct_queries':[i for i, hit in enumerate(direct) if hit],
                        'coverage_decisions': decisions,
                        'gap_eligible':topic_ok and any(matched),
                        'gap_score':max(coverage,default=0)+.05*max((len(title & tokens(q))/max(1,len(tokens(q))) for q in queries),default=0)})
    return sorted(results,key=lambda row:(-row['gap_eligible'], -len(row['direct_queries']),
                                          -row['gap_score'],row['paper'].title.casefold(),row['paper'].url))


def sufficient(rows, query_count):
    qualified = [r for r in rows if r['gap_eligible'] and r['direct_queries']]
    covered = {q for r in qualified for q in r['direct_queries']}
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
