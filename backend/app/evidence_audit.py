"""Bounded embedding-only audit of an owned frozen snapshot. Never runs generation."""
import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from app import fulltext_store,rag_store
from app.document_tools import parse_document
from app.embedding_store import input_hash,profile_for
from app.evidence_eval import compare
from app.evidence_selection import STAGES
from app.job_execution import JobExecution,current_execution
from app.job_store import transaction
from app.llm_client import LLMClient


async def run(args):
    snapshot=await rag_store.frozen(args.owner,args.snapshot)
    old_metadata=snapshot.get('metadata',{}).get('fulltext',{})
    documents=[d for d in old_metadata.get('documents',[]) if d.get('document_id')]
    if not args.live_embeddings:
        print(json.dumps({'snapshot':args.snapshot,'documents':len(documents),'embedding_model':args.embedding_model,
                          'check_only':True,'note':'Use --live-embeddings for bounded paid embedding requests; no generation requests'},indent=2));return
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'embedding-checkpoints.json').exists():
        raise ValueError('Audit output already has checkpoints; inspect them and use a new directory for a new audit')
    async def save(progress):
        (args.output/'embedding-checkpoints.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2),encoding='utf-8')
    execution=JobExecution(uuid4(),[],save,token_budget=200000,call_budget=20)
    token=current_execution.set(execution)
    client=LLMClient(embedding_model=args.embedding_model)
    client.cache_embeddings=True
    try:
        profile,_=profile_for(args.embedding_model)
        query=snapshot['query']
        q=(await client.embed_texts([query],stage='evidence_audit_query'))[0]
        baselines=await client.embed_texts([p['title']+'. '+p['abstract'] for p in snapshot['papers']],stage='evidence_audit_abstracts')
        stage_values=await client.embed_texts([query+'\nEvidence needed: '+v for v in STAGES.values()],stage='evidence_audit_stages')
        cases=[]
        for meta in documents[:1]:
            old=await fulltext_store.by_id(meta['document_id'])
            async with transaction() as connection:
                version=(await(await connection.execute('SELECT paper_version_id FROM fulltext_documents WHERE id=%s',(old['id'],))).fetchone())['paper_version_id']
            new=await parse_document(version)
            old_chunks=[{**c,'paper_id':meta['paper_id']} for c in old['chunks']]
            new_chunks=[{**c,'paper_id':meta['paper_id']} for c in new['chunks'] if c.get('category')!='references' and c.get('kind')!='caption'][:80]
            old_vectors=await client.embed_texts([c['text'] for c in old_chunks],stage='evidence_audit_old_cached')
            texts=['Section: '+' > '.join(c.get('section_path',[]))+'\n'+c['text'] for c in new_chunks]
            new_vectors=await client.embed_texts(texts,stage='evidence_audit_structured')
            await fulltext_store.link_vectors(new_chunks,profile,[input_hash(t) for t in texts])
            common={'query_vector':q,'baseline_vectors':baselines,'stage_vectors':dict(zip(STAGES,stage_values,strict=True))}
            cases.append({'query':query,'old':{**common,'candidates':old_chunks,'vectors':old_vectors},
                          'structured':{**common,'candidates':new_chunks,'vectors':new_vectors}})
        reports=[compare(case) for case in cases]
        (args.output/'cases.json').write_text(json.dumps(cases,ensure_ascii=False),encoding='utf-8')
        (args.output/'comparison.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
        stats={'model':args.embedding_model,'calls':execution.calls,'tokens':execution.used_tokens,'generation_calls':0,'reports':reports}
        (args.output/'audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in stats.items() if k!='reports'},ensure_ascii=False))
        for report in reports:print(json.dumps(report['comparisons'],ensure_ascii=False,indent=2))
    finally:
        await client.close();current_execution.reset(token)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',required=True);parser.add_argument('--owner',required=True)
    parser.add_argument('--embedding-model',required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--live-embeddings',action='store_true')
    asyncio.run(run(parser.parse_args()))


if __name__=='__main__':main()
