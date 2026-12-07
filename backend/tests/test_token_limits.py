"""No hidden token caps when interactive research limits are disabled."""
import json
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock,patch
from uuid import uuid4

import httpx
from openai import AsyncOpenAI
from app.config import settings
from app.job_execution import JobExecution,JobAborted,current_execution
from app.llm_client import LLMClient
from app.model_options import request_parameters
from app.models import LLMCallMetrics


class TokenLimitTest(unittest.IsolatedAsyncioTestCase):
    def test_request_options_cannot_leave_hidden_output_caps(self):
        option={'supports_json_mode':True,'token_limit_parameter':'max_completion_tokens',
                'request_options':{'max_tokens':4096,'max_completion_tokens':2048,'seed':17}}
        with patch('app.model_options.model_entry',return_value=option):
            unbounded=request_parameters('test',None)
            self.assertNotIn('max_tokens',unbounded)
            self.assertNotIn('max_completion_tokens',unbounded)
            self.assertEqual(unbounded['seed'],17)
            bounded=request_parameters('test',123)
            self.assertEqual(bounded['max_completion_tokens'],123)
            self.assertNotIn('max_tokens',bounded)

    async def test_unbounded_completion_exceeds_all_old_token_gates_and_replays(self):
        progress=[];job=uuid4();sent=[]
        for attempt in range(2):
            execution=JobExecution(job,progress,AsyncMock(),token_budget=1,enforce_token_limits=False,compact_outputs=True)
            execution.agent_budget=True
            trace=[]
            async def provider(limit):
                self.assertIsNone(limit)
                sent.append(limit)
                trace.append(LLMCallMetrics(stage='agent_revision',operation='completion',model='test',total_tokens=600000,completion_tokens=12000))
                return {'ok':True}
            result=await execution.model_call('agent_revision','test',['input'],provider,trace,completion=True)
            self.assertTrue(result['ok'])
            self.assertEqual(execution.used_tokens,600000)
            self.assertIsNone(progress[0]['reservation']['output'])
        self.assertEqual(sent,[None])

    async def test_call_limits_and_explicit_experiment_budgets_are_preserved(self):
        with patch('app.job_execution.settings',replace(settings,token_limits_enabled=False)):
            interactive=JobExecution(uuid4(),[],AsyncMock())
            self.assertFalse(interactive.enforce_token_limits)
            explicit=JobExecution(uuid4(),[],AsyncMock(),token_budget=1)
            self.assertTrue(explicit.enforce_token_limits)
        operation=AsyncMock()
        with self.assertRaisesRegex(JobAborted,'model_budget_exhausted'):
            await explicit.model_call('test','test',['input'],operation,[],completion=True)
        interactive.calls=interactive.call_budget
        with self.assertRaisesRegex(JobAborted,'model_budget_exhausted'):
            await interactive.model_call('test','test',['input'],operation,[],completion=True)
        operation.assert_not_awaited()

    async def test_unknown_provider_usage_does_not_crash_without_output_cap(self):
        execution=JobExecution(uuid4(),[],AsyncMock(),enforce_token_limits=False)
        trace=[]
        async def provider(limit):
            trace.append(LLMCallMetrics(stage='test',operation='completion',model='test',total_tokens=None))
            return {'ok':True}
        await execution.model_call('test','test',['input'],provider,trace,completion=True)
        self.assertGreater(execution.used_tokens,0)
        self.assertGreater(execution.provider_usage()['text_tokens'],0)

    async def test_json_http_request_omits_caps_even_when_provider_reports_long_output(self):
        received=[]
        def provider(request):
            body=json.loads(request.content);received.append(body)
            self.assertNotIn('max_tokens',body);self.assertNotIn('max_completion_tokens',body)
            return httpx.Response(200,json={'id':'r1','object':'chat.completion','created':0,'model':'test',
                'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':'{"ok":true}'}}],
                'usage':{'prompt_tokens':20,'completion_tokens':10000,'total_tokens':10020}})
        route={'provider':'test','base_url':'https://model.invalid/v1','api_key':'test','api_model':'test'}
        sdk=AsyncOpenAI(api_key='test',base_url=route['base_url'],http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)),max_retries=0)
        execution=JobExecution(uuid4(),[],AsyncMock(),enforce_token_limits=False,compact_outputs=True);execution.agent_budget=True
        token=current_execution.set(execution)
        try:
            with patch('app.llm_client.connection_for',return_value=route),patch('app.llm_client.AsyncOpenAI',return_value=sdk), \
                 patch('app.llm_client.model_entry',return_value={'supports_json_mode':True}), \
                 patch('app.model_options.model_entry',return_value={'supports_json_mode':True}), \
                 patch('app.llm_client.temperature_parameter',return_value={}):
                client=LLMClient(model='test')
                result=await client.complete_json('Return JSON','Return JSON',stage='agent_revision')
                self.assertTrue(result['ok'])
                self.assertEqual(client.completion_tokens,10000)
                native=await client.complete_tool_turn([{'role':'user','content':'Finish'}],[],stage='agent_plan_1')
                self.assertEqual(native['content'],'{"ok":true}')
            self.assertEqual(len(received),2)
        finally:
            current_execution.reset(token);await sdk.close()

    async def test_nested_retrieval_inherits_disabled_limits_after_old_total_is_exceeded(self):
        from types import SimpleNamespace
        from app.models import ResearchRequest
        from app.rag import retrieve_checkpointed
        parent=JobExecution(uuid4(),[],AsyncMock(),enforce_token_limits=False)
        parent.rag_owner='owner';parent.used_tokens=600000
        client=SimpleNamespace(execution=parent,calls=[],prompt_tokens=0,completion_tokens=0,total_tokens=0)
        async def operation(owner):
            child=current_execution.get()
            self.assertFalse(child.enforce_token_limits)
            async def provider(limit):
                self.assertIsNone(limit)
                client.calls.append(LLMCallMetrics(stage='test',operation='completion',model='test',prompt_tokens=5,completion_tokens=5,total_tokens=10))
                return {'ok':True}
            return await child.model_call('test','test',['input'],provider,client.calls,completion=True)
        token=current_execution.set(parent)
        try:
            result=await retrieve_checkpointed(client,ResearchRequest(topic='Test unlimited retrieval'),operation=operation,signature_parts=['test-unlimited'])
        finally:current_execution.reset(token)
        self.assertTrue(result['ok'])
        self.assertEqual(parent.used_tokens,600010)
        self.assertEqual(parent.calls,1)
        self.assertIs(client.execution,parent)
