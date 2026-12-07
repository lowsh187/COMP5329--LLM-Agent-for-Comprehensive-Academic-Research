"""Deterministic relevance + marginal evidence coverage. Scores are not probabilities."""
import re
from app.literature_clustering import cosine
from app.evidence_chunks import category

SELECTION_VERSION = 'relevance-novelty-stage-gate-coverage-v4'
STAGES = {
    'positioning': 'Research problem, existing approaches, contributions and related work.',
    'gap': 'Limitations, assumptions, failure conditions and unresolved research questions.',
    'methods': 'Method architecture, implementation, data, comparison groups and experimental environment.',
    'evaluation': 'Evaluation metrics, experimental controls, reproducibility, results and validity threats.',
}
FACETS = {
    'methods': {'methods','architecture','implementation','capability','permission','contract','pipeline'},
    'evaluation': {'evaluation','experiment','replay','observability','benchmark','metric','validation'},
    'limitations': {'limitations','limitation','boundary','boundaries','unresolved','challenge','assumption'},
    'results': {'results','accuracy','latency','precision','recall','outperform'},
}


def facets(chunk):
    words=set(re.findall(r'[a-z]+',(' '.join(chunk.get('section_path',[]))+' '+chunk['text']).casefold()))
    return {name for name,terms in FACETS.items() if words.intersection(terms)}


def select(candidates,vectors,query_vector,stage_vectors,baseline_vectors,*,budget=10800,limit=6,pair_scores=None):
    """Apply a relative relevance gate before novelty; never fill K with rejected items."""
    raw=[cosine(query_vector,v) for v in vectors]
    ceiling=max(raw,default=0)
    gate=max(0,ceiling*.60)
    eligible=[]; audit=[]
    for chunk,vector,score in zip(candidates,vectors,raw,strict=True):
        if chunk.get('section_path'):chunk={**chunk,'category':category(chunk['section_path'])}
        skip=chunk.get('category')=='references' or chunk.get('kind')=='caption'
        stage_scores={name:cosine(v,vector) for name,v in stage_vectors.items()}
        section_match=chunk.get('category') in {'methods','limitations','results'} and max(stage_scores.values(),default=score)>=gate*.8
        reason='references_or_caption' if skip else 'below_relative_relevance_gate' if score<gate and not section_match else None
        relevance=max(score,max(stage_scores.values(),default=score))
        # Optional pairwise reranker must score the actual query+passage, not just a topic class.
        if pair_scores is not None: relevance=float(pair_scores[chunk['id']])
        row={**chunk,'cosine':score,'relevance':max(0,min(1,relevance)),
             'stage_relevance':stage_scores,'facets':sorted(facets(chunk)),'eligible':reason is None,'reason':reason}
        audit.append({key:value for key,value in row.items() if key!='text'})
        if reason is None:eligible.append((row,vector))
    selected=[];selected_vectors=[];covered=set();used=0
    while eligible and len(selected)<limit:
        scored=[]
        for row,vector in eligible:
            if sum(x['paper_id']==row['paper_id'] for x in selected)>=4 or used+len(row['text'])>budget:continue
            same=[x for x in selected if x['paper_id']==row['paper_id']]
            method_available=any(x['paper_id']==row['paper_id'] and x.get('category')=='methods' and x.get('kind')=='paragraph'
                and used+len(x['text'])<=budget for x,_ in eligible)
            if (len(same)==3 and method_available and not any(x.get('category')=='methods' and x.get('kind')=='paragraph' for x in same)
                and not (row.get('category')=='methods' and row.get('kind')=='paragraph')):continue
            if row.get('category')=='background' and any(x['paper_id']==row['paper_id'] and x.get('category')=='background' for x in selected):continue
            # A second table must not crowd out an available method explanation.
            # This constraint only considers candidates that already passed relevance checks.
            if (row.get('kind')=='table' and any(x['paper_id']==row['paper_id'] and x.get('kind')=='table' for x in selected)
                and not any(x['paper_id']==row['paper_id'] and x.get('category')=='methods' and x.get('kind')=='paragraph' for x in selected)
                and any(x['paper_id']==row['paper_id'] and x.get('category')=='methods' and x.get('kind')=='paragraph' for x,_ in eligible)):
                continue
            repeats=[cosine(vector,v) for v in [*baseline_vectors,*selected_vectors]]
            redundancy=max(repeats,default=0)
            novelty=max(0,1-max(0,redundancy))
            # Abstracts and conclusions add little when their summaries are already supplied.
            if row.get('category') in {'abstract','conclusion'}:novelty*=.25
            new=set(row['facets'])-covered
            coverage=len(new)/len(FACETS)
            score=.65*row['relevance']+.25*novelty+.10*coverage
            # Suppress semantic copies, not only overlapping character ranges.
            if selected_vectors and max(cosine(vector,v) for v in selected_vectors)>.94:continue
            scored.append((score,row['id'],row,vector,novelty,coverage,redundancy))
        if not scored:break
        _,_,row,vector,novelty,coverage,redundancy=sorted(scored,key=lambda v:(-v[0],v[1]))[0]
        # Prefer novel evidence over re-supplying a near-copy of an abstract.
        if row.get('category') in {'abstract','conclusion'} and redundancy>.85:
            eligible=[pair for pair in eligible if pair[0]['id']!=row['id']];continue
        row={**row,'selection_score':.65*row['relevance']+.25*novelty+.10*coverage,
             'novelty':novelty,'new_facet_coverage':coverage,'redundancy':redundancy,
             'best_stage':max(row['stage_relevance'],key=row['stage_relevance'].get) if row['stage_relevance'] else 'topic'}
        selected.append(row);selected_vectors.append(vector);covered.update(row['facets']);used+=len(row['text'])
        eligible=[pair for pair in eligible if pair[0]['id']!=row['id']]
    return {'selected_chunks':selected,'selection':{'version':SELECTION_VERSION,'method':'pair-reranker+MMR' if pair_scores else 'embedding+MMR',
        'weights':{'relevance':.65,'novelty':.25,'coverage':.10},'relative_gate':gate,
        'gate_calibration':'heuristic; not human calibrated','context_characters':used,'context_budget':budget,
        'covered_facets':sorted(covered),'ranking':audit,'information_gain':'proxy for nonredundancy and evidence facets, not entropy reduction'}}
