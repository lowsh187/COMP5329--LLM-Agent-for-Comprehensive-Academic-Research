"""Offline, equal-context comparison. Optional human judgments are never inferred from scores."""
import argparse
import json
from pathlib import Path
from app.evidence_selection import facets,select
from app.literature_clustering import cosine
from app.retrieval_metrics import evaluate


def top_cosine(data,budget,per_paper=2):
    scored=sorted(zip(data['candidates'],data['vectors'],strict=True),key=lambda pair:(-cosine(data['query_vector'],pair[1]),pair[0]['id']))
    selected=[];used=0
    for chunk,_ in scored:
        if len(selected)>=6:break
        if sum(c['paper_id']==chunk['paper_id'] for c in selected)>=per_paper:continue
        if used+len(chunk['text'])>budget:continue
        selected.append(chunk);used+=len(chunk['text'])
    return selected


def summarize(chunks,data,grades,budget):
    lookup={c['id']:v for c,v in zip(data['candidates'],data['vectors'],strict=True)}
    pairs=[cosine(lookup[a['id']],lookup[b['id']]) for i,a in enumerate(chunks) for b in chunks[i+1:]]
    result={'ids':[c['id'] for c in chunks],'pages':[[c['page'],c.get('page_end',c['page'])] for c in chunks],
        'characters':sum(len(c['text']) for c in chunks),'budget':budget,
        'facets':sorted(set().union(*(facets(c) for c in chunks))),
        'mean_pair_similarity':sum(pairs)/len(pairs) if pairs else None,
        'mean_abstract_similarity':sum(max((cosine(lookup[c['id']],v) for v in data.get('baseline_vectors',[])),default=0) for c in chunks)/len(chunks) if chunks else None}
    if grades is not None:
        result['judged_metrics']=evaluate(result['ids'],grades,6)
    else:result['judged_metrics']=None;result['warning']='No human judgments; precision/recall are not measurable'
    return result


def compare(case,budget=10800):
    old,new=case['old'],case['structured']
    joint=select(new['candidates'],new['vectors'],new['query_vector'],new.get('stage_vectors',{}),new.get('baseline_vectors',[]),budget=budget)
    return {'query':case['query'],'budget_unit':'characters','comparisons':{
        'legacy_actual_top2':summarize(top_cosine(old,budget),old,case.get('old_grades'),budget),
        'old_chunks_cosine':summarize(top_cosine(old,budget,4),old,case.get('old_grades'),budget),
        'structured_cosine':summarize(top_cosine(new,budget,4),new,case.get('structured_grades'),budget),
        'structured_joint':summarize(joint['selected_chunks'],new,case.get('structured_grades'),budget)},
        'selection_policy':joint['selection']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--budget',type=int,default=10800)
    args=parser.parse_args()
    cases=json.loads(args.input.read_text(encoding='utf-8-sig'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps([compare(c,args.budget) for c in cases],ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Offline evidence comparison saved: {args.output}; no model requests made')


if __name__=='__main__':main()
