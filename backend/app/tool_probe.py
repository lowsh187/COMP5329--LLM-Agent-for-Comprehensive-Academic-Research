"""Explicit bounded live test of a provider's tool request/result protocol."""
import argparse
import asyncio
import json
from uuid import uuid4
from app.job_execution import JobExecution,current_execution
from app.llm_client import LLMClient
from app.native_tools import capability_key,native_definitions
from app.job_store import transaction


async def probe(model):
    # Two tiny calls; do not invoke research tools or run a research task.
    from psycopg.types.json import Jsonb
    probe_id=uuid4()
    async with transaction() as c:
        await c.execute('INSERT INTO native_tool_probes(id,model) VALUES (%s,%s)',(probe_id,model))
    async def save(items):
        async with transaction() as c:
            await c.execute('UPDATE native_tool_probes SET progress=%s WHERE id=%s',(Jsonb(items),probe_id))
    execution=JobExecution(probe_id,[],save,token_budget=5000,call_budget=2,compact_outputs=True)
    token=current_execution.set(execution)
    client=LLMClient(model=model)
    try:
        tools=native_definitions([{'name':'echo_marker','description':'Return the provided marker.',
            'parameters':{'type':'object','properties':{'marker':{'type':'string','enum':['verified-marker']}},
                          'required':['marker'],'additionalProperties':False}}])
        messages=[{'role':'user','content':'Call echo_marker once with marker verified-marker. After the tool result reply OK.'}]
        first=await client.complete_tool_turn(messages,tools,stage='tool_probe',tool_choice='required')
        calls=first.get('tool_calls',[])
        if len(calls)!=1 or json.loads(calls[0]['function']['arguments'])!={'marker':'verified-marker'}:
            raise ValueError('Tool request probe failed')
        messages.extend([first,{'role':'tool','tool_call_id':calls[0]['id'],'content':'{"marker":"verified-marker"}'}])
        final=await client.complete_tool_turn(messages,tools,stage='tool_probe_result',tool_choice='none')
        if final.get('tool_calls') or not final.get('content'):raise ValueError('Tool result probe failed')
        async with transaction() as c:
            await c.execute('INSERT INTO native_tool_capabilities(id,verified) VALUES (%s,true) ON CONFLICT(id) DO UPDATE SET verified=true,verified_at=now()',
                            (capability_key(model),))
            await c.execute("UPDATE native_tool_probes SET status='succeeded' WHERE id=%s",(probe_id,))
        return {'verified':True,'model':model,'calls':execution.calls,'tokens':execution.used_tokens}
    except BaseException:
        async with transaction() as c:
            await c.execute("UPDATE native_tool_probes SET status='failed_or_unknown' WHERE id=%s",(probe_id,))
        raise
    finally:
        await client.close();current_execution.reset(token)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True);parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    if not args.live:print('Check only. Add --live to make at most two small model requests.');return
    try:print(json.dumps(asyncio.run(probe(args.model))))
    except BaseException as exc:
        print('Tool probe failed: '+type(exc).__name__+'. No automatic retries or verification flag.');raise SystemExit(1)


if __name__=='__main__':main()
