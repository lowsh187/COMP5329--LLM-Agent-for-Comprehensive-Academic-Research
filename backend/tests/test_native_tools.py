import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock,patch
from uuid import uuid4
import httpx
from openai import AsyncOpenAI
from app.native_tools import native_definitions,parse_message
from app.research_tools import MAX_TOOL_CALLS, tool_definitions
from app.llm_client import LLMClient
from app.job_execution import JobExecution,current_execution


class NativeToolsTest(unittest.IsolatedAsyncioTestCase):
    def test_strict_schema_does_not_modify_json_definitions(self):
        definitions=tool_definitions()
        native=native_definitions(definitions,strict=True)
        self.assertTrue(all(t['function']['strict'] for t in native))
        self.assertNotIn('strict',definitions[0])
        self.assertEqual(native[0]['function']['parameters']['required'],['query','limit','cursor'])

    async def test_native_transport_accepts_empty_content_tracks_usage_and_replays(self):
        requests=[]
        def provider(request):
            body=json.loads(request.content);requests.append(body)
            self.assertNotIn('response_format',body)
            self.assertFalse(body['parallel_tool_calls'])
            return httpx.Response(200,json={'id':'r1','object':'chat.completion','created':0,'model':'test',
                'choices':[{'index':0,'finish_reason':'tool_calls','message':{'role':'assistant','content':None,'tool_calls':[
                    {'id':'call_1','type':'function','function':{'name':'read_evidence','arguments':'{"ids":["C2"]}'}},
                    {'id':'call_2','type':'function','function':{'name':'read_papers','arguments':'{"ids":["P1"]}'}}]}}],
                'usage':{'prompt_tokens':20,'completion_tokens':10,'total_tokens':30}})
        progress=[]
        async def save(items):progress[:]=items
        route={'provider':'test','base_url':'https://model.invalid/v1','api_key':'test','api_model':'test'}
        sdk=AsyncOpenAI(api_key='test',base_url=route['base_url'],http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)),max_retries=0)
        try:
            for _ in range(2):
                execution=JobExecution(uuid4(),progress,save)
                token=current_execution.set(execution)
                try:
                    with patch('app.llm_client.connection_for',return_value=route),patch('app.llm_client.AsyncOpenAI',return_value=sdk), \
                         patch('app.llm_client.request_parameters',return_value={'response_format':{'type':'json_object'}}), \
                         patch('app.llm_client.temperature_parameter',return_value={}):
                        client=LLMClient(model='test')
                        result=await client.complete_tool_turn([{'role':'user','content':'read evidence'}],native_definitions(tool_definitions()),stage='agent_plan_1')
                        self.assertEqual([c['id'] for c in result['tool_calls']],['call_1','call_2'])
                        self.assertEqual(client.total_tokens,30)
                        self.assertEqual(execution.used_tokens,30)
                finally:current_execution.reset(token)
            self.assertEqual(len(requests),1)
        finally:await sdk.close()

    def test_invalid_names_duplicate_ids_arguments_and_truncation_are_rejected(self):
        call=lambda name,args:SimpleNamespace(id='id',type='function',function=SimpleNamespace(name=name,arguments=args))
        for calls,finish in [([call('shell','{}')],'tool_calls'),([call('read_papers','[]')],'tool_calls'),
                              ([call('read_papers','{')],'tool_calls'),
                              ([call('read_papers','{}')]*2,'tool_calls'),([], 'length')]:
            with self.assertRaises(ValueError):
                parse_message(SimpleNamespace(tool_calls=calls,content=None),finish,native_definitions(tool_definitions()))

    def test_one_to_four_calls_are_accepted_but_five_are_rejected(self):
        calls=[SimpleNamespace(id=f'call_{i}',type='function',function=SimpleNamespace(
            name='search_library',arguments='{"query":"mechanism"}')) for i in range(5)]
        definitions=native_definitions(tool_definitions())
        for count in range(1,5):
            parsed=parse_message(SimpleNamespace(tool_calls=calls[:count],content=None), 'tool_calls',definitions)
            self.assertEqual([c['id'] for c in parsed['tool_calls']], [c.id for c in calls[:count]])
        with self.assertRaisesRegex(ValueError,'native_tool_call_limit_exceeded'):
            parse_message(SimpleNamespace(tool_calls=calls,content=None),'tool_calls',definitions)

    async def test_batch_preflight_rejects_invalid_later_calls_and_total_budget(self):
        from test_autonomous import SNAPSHOT,DOCUMENT
        from app.research_tools import ResearchTools,ToolAction
        from app.job_execution import JobAborted
        from pydantic import ValidationError
        gateway=ResearchTools(JobExecution(uuid4(),[],AsyncMock()),SNAPSHOT,[('P1',DOCUMENT)])
        first=ToolAction(tool='read_evidence',arguments={'ids':['C2']},reason='Read valid evidence')
        for second,error in [(ToolAction(tool='read_evidence',arguments={'ids':['foreign']},reason='Read unknown evidence'),ValueError),
                             (ToolAction(tool='search_library',arguments={'query':'mechanism','path':'outside'},reason='Invalid extra parameter'),ValidationError),
                             (ToolAction(tool='inspect_visual',arguments={'ids':['C2']},reason='Wrong evidence type'),ValueError)]:
            with self.assertRaises(error):gateway.validate_batch([first,second])
            self.assertEqual(gateway.count,0)
            self.assertEqual(gateway.trace,[])
        with self.assertRaises(ValueError):gateway.validate_batch([first]*5)
        gateway.count = MAX_TOOL_CALLS - 1
        with self.assertRaisesRegex(JobAborted,'tool_budget_exhausted'):gateway.validate_batch([first,first])

    async def test_invalid_second_native_call_prevents_first_call_dispatch(self):
        from test_autonomous import StubLLM,SNAPSHOT,DOCUMENT
        from app.autonomous import run_autonomous
        from app.models import ResearchRequest
        from app.research_tools import ResearchTools
        execution=JobExecution(uuid4(),[],AsyncMock());execution.rag_owner='owner'
        client=StubLLM(execution)
        client.complete_tool_turn=AsyncMock(return_value={'role':'assistant','content':None,'tool_calls':[
            {'id':'first','type':'function','function':{'name':'search_library','arguments':'{"query":"mechanism"}'}},
            {'id':'second','type':'function','function':{'name':'read_evidence','arguments':'{"ids":["foreign"]}'}}]})
        gateway=ResearchTools(execution,SNAPSHOT,[('P1',DOCUMENT)])
        token=current_execution.set(execution)
        try:
            with patch('app.autonomous.settings',SimpleNamespace(database_url='test',rag_enabled=True)), \
                 patch('app.native_tools.resolve_protocol',AsyncMock(return_value='native')), \
                 patch('app.rag.retrieve_checkpointed',AsyncMock(return_value=SNAPSHOT)), \
                 patch('app.research_tools.ResearchTools.from_snapshot',AsyncMock(return_value=gateway)), \
                 patch.object(gateway,'call',wraps=gateway.call) as dispatch:
                with self.assertRaisesRegex(ValueError,'outside the frozen document pool'):
                    await run_autonomous(client,ResearchRequest(topic='Test mechanism research',execution_mode='autonomous',
                        tool_protocol='native',generation_model='test',temperature=.3))
                # Only the coordinator's initial abstract read ran; neither model-requested tool ran.
                self.assertEqual(dispatch.await_count,1)
                self.assertEqual(dispatch.await_args.args[0].tool,'read_papers')
                self.assertEqual(gateway.count,1)
        finally:current_execution.reset(token)

    async def test_native_agent_observes_results_and_replay_executes_no_provider_calls(self):
        from test_autonomous import StubLLM,SNAPSHOT,DOCUMENT
        from app.autonomous import run_autonomous
        from app.models import ResearchRequest,LLMCallMetrics
        from app.research_tools import ResearchTools
        class NativeStub(StubLLM):
            async def complete_tool_turn(self,messages,tools,*,stage):
                async def operation(limit):
                    self.sent.append(stage)
                    self.calls.append(LLMCallMetrics(stage=stage,operation='completion',model='test',total_tokens=30))
                    if stage=='agent_plan_1':return {'role':'assistant','content':None,'tool_calls':[{'id':'call_1','type':'function',
                        'function':{'name':'read_evidence','arguments':'{"ids":["C2"]}'}},
                        {'id':'call_2','type':'function','function':{'name':'inspect_visual','arguments':'{"ids":["C3"]}'}}]}
                    self_test.assertEqual([m['tool_call_id'] for m in messages[-2:]],['call_1','call_2'])
                    self_test.assertEqual(json.loads(messages[-2]['content'])['items'][0]['id'],'C2')
                    self_test.assertEqual(json.loads(messages[-1]['content'])['items'][0]['id'],'C3')
                    return {'role':'assistant','content':'Evidence sufficient.'}
                return await self.execution.model_call(stage,'test',[json.dumps(messages),json.dumps(tools)],operation,self.calls,completion=True)
        self_test=self;progress=[];job_id=uuid4()
        async def save(items):progress[:]=items
        for attempt in range(3):
            if attempt==2:
                # Simulate a crash after the first call, before the second call in the same batch.
                stop=next(i for i,r in enumerate(progress) if r["name"]=="tool:inspect_visual")
                del progress[stop:]
            execution=JobExecution(job_id,progress,save);execution.rag_owner='owner'
            client=NativeStub(execution);gateway=ResearchTools(execution,SNAPSHOT,[('P1',DOCUMENT)])
            request=ResearchRequest(topic='Test mechanism research',execution_mode='autonomous',tool_protocol='native',generation_model='test',temperature=.3)
            token=current_execution.set(execution)
            try:
                with patch('app.autonomous.settings',SimpleNamespace(database_url='test',rag_enabled=True)), \
                     patch('app.native_tools.resolve_protocol',AsyncMock(side_effect=lambda model,requested: 'native' if requested=='native' else 'json')), \
                     patch('app.rag.retrieve_checkpointed',AsyncMock(return_value=SNAPSHOT)), \
                     patch('app.research_tools.ResearchTools.from_snapshot',AsyncMock(return_value=gateway)):
                    result=await run_autonomous(client,request)
                    self.assertEqual(result.agent_execution['protocol'],'native_function_calling')
                    self.assertEqual([a['tool_call_id'] for a in result.agent_execution['actions'] if 'tool_call_id' in a],['call_1','call_2'])
                    self.assertIn('C3',result.agent_execution['evidence_ids'])
                    self.assertEqual(execution.position,len(progress))
                    if attempt==1:self.assertEqual(client.sent,[])
                    if attempt==2:self.assertNotIn('agent_plan_1',client.sent)
            finally:current_execution.reset(token)
