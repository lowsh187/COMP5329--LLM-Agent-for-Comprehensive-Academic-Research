"""Regression checks for the real abstract-only run and atomic final design updates."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock,patch
from uuid import uuid4

from app.autonomous import ResearchSpecification, ReviewDecision, run_autonomous
from app.expansion_ranking import gap_rows,index_text,sufficient
from app.fulltext import enrich,pdf_indices,pdf_availability
from app.job_execution import JobExecution,current_execution
from app.models import Paper,ResearchRequest
from app.report_quality import assess_report,invalid_review_defects
from app.research_tools import ResearchTools
from test_autonomous import StubLLM,SNAPSHOT,DOCUMENT


class QualityRegressionTest(unittest.IsolatedAsyncioTestCase):
    def test_real_candidates_reject_generic_survey_and_preserve_poisoning_work(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/expansion-cybersecurity.json').read_text(encoding='utf-8'))
        papers=[Paper.model_validate(p) for p in fixture['candidates']]
        rows=gap_rows(papers,fixture['topic'],fixture['queries'],fixture['purpose'])
        by_title={r['paper'].title:r for r in rows}
        self.assertFalse(by_title['A Comprehensive Survey on Pretrained Foundation Models: A History from BERT to ChatGPT']['gap_eligible'])
        self.assertTrue(by_title['Detecting and Preventing Data Poisoning Attacks on AI Models']['gap_eligible'])
        self.assertEqual(rows[0]['paper'].title,'Detecting and Preventing Data Poisoning Attacks on AI Models')
        self.assertFalse(sufficient(rows,2))
        reversed_rows=gap_rows(list(reversed(papers)),fixture['topic'],fixture['queries'],fixture['purpose'])
        self.assertEqual([r['paper'].title for r in rows],[r['paper'].title for r in reversed_rows])
        self.assertLessEqual(sum(len(index_text(p,fixture['queries']).encode())+128 for p in papers),20000)
        self.assertEqual(papers[0].abstract,fixture['candidates'][0]['abstract'])

    def test_index_excerpt_is_utf8_safe_and_does_not_cut_the_source(self):
        p=Paper(title='Quantum calibration control',abstract='测量证据。'*500,authors=[],url='https://example.invalid/p')
        original=p.abstract
        text=index_text(p,['quantum calibration control'])
        self.assertLessEqual(len(text.encode()),700)
        self.assertNotIn('\ufffd',text)
        self.assertEqual(p.abstract,original)

    async def test_revision_updates_fields_manifest_and_evaluation_without_an_extra_call(self):
        from app.pipeline import run_evaluation
        progress=[];job=uuid4()
        for attempt in range(2):
            execution=JobExecution(job,progress,AsyncMock());execution.rag_owner='owner'
            client=StubLLM(execution);gateway=ResearchTools(execution,SNAPSHOT,[('P1',DOCUMENT)])
            token=current_execution.set(execution)
            try:
                with patch('app.autonomous.settings',SimpleNamespace(database_url='test',rag_enabled=True)), \
                     patch('app.rag.retrieve_checkpointed',AsyncMock(return_value=SNAPSHOT)), \
                     patch('app.native_tools.resolve_protocol',AsyncMock(return_value='json')), \
                     patch('app.research_tools.ResearchTools.from_snapshot',AsyncMock(return_value=gateway)), \
                     patch('app.pipeline.run_evaluation',wraps=run_evaluation) as evaluation:
                    result=await run_autonomous(client,ResearchRequest(topic='Test mechanism research',execution_mode='autonomous',
                        generation_model='test',reviewer_model='test',embedding_model='test',temperature=.3))
                self.assertEqual(result.methodology,'Revised methodology with a matched control group.')
                self.assertEqual(result.hypothesis,'The revised hypothesis isolates the matched-control comparison.')
                self.assertEqual(result.agent_execution['specification']['hypothesis'],result.hypothesis)
                self.assertNotEqual(result.agent_execution['initial_specification']['hypothesis'],result.hypothesis)
                self.assertEqual(evaluation.call_args.args[3]['hypothesis'],result.hypothesis)
                self.assertEqual(evaluation.call_args.args[3]['methodology'],result.methodology)
                self.assertEqual(result.agent_execution['evaluation_assessment']['independence'],'same_model')
                self.assertEqual(execution.position,len(progress))
                self.assertEqual(len(client.sent),0 if attempt else 9)
            finally:current_execution.reset(token)

    def test_completion_keeps_evidence_limits_and_catches_invalid_statistics_and_ids(self):
        spec=ResearchSpecification(gap='A gap',question='A question',hypothesis='A hypothesis',mechanism='A mechanism',
            methodology='A method',baselines=['Control'],metrics=['Accuracy'],limitations=['Abstracts only'],evidence_ids=['P1'])
        evidence={'items':[{'id':'P1','source_type':'abstract','abstract':'An abstract'}],'omitted_ids':[]}
        review=ReviewDecision(high_impact_defects=[],revision_needed=False,unresolved_requirements=['Power analysis remains unspecified'])
        q=assess_report('The hypothesis is falsified if statistically indistinguishable from the baseline (P1).',spec,evidence,'planning_limit',review)
        self.assertEqual(q['status'],'needs_revision')
        for warning in ['abstract_only_evidence','planning_stopped_without_evidence_ready','nonsignificance_used_as_falsification','unresolved_design_requirements']:
            self.assertIn(warning,q['warnings'])
        self.assertEqual(q['semantic_claim_audit'],'not_performed')
        with self.assertRaisesRegex(ValueError,'not read'):
            assess_report('Evidence from P999.',spec,evidence,'evidence_ready',review)

    def test_deterministic_review_validation_rejects_reversed_interval_width(self):
        bad='The ±3 margin is narrower than the ±2 margin.'
        self.assertEqual(invalid_review_defects([bad]),[bad])
        self.assertEqual(invalid_review_defects(['The ±2 margin is narrower than the ±3 margin.']),[])

    async def test_read_result_exposes_continuation_for_omitted_items(self):
        papers={"snapshot_id":"continuation","papers":[
            {"title":f"Paper {i}","abstract":"evidence "*1200,"authors":[],"url":f"https://example.invalid/{i}"}
            for i in range(3)]}
        tools=ResearchTools(JobExecution(uuid4(),[],AsyncMock()),papers,[])
        from app.research_tools import ToolAction
        result=await tools.call(ToolAction(tool='read_papers',arguments={'ids':['P1','P2','P3']},reason='Read evidence',return_bytes=1024))
        self.assertTrue(result['truncated'])
        self.assertFalse(result['continuation']['complete'])
        self.assertEqual(result['continuation']['arguments']['ids'],result['omitted_ids'])

    async def test_pdf_budget_skips_missing_links_and_keeps_fifth_paper_number(self):
        papers=[Paper(title=f'Calibration study {i}',abstract='Quantum calibration controls.',authors=[],url=f'https://example.invalid/{i}') for i in range(4)]
        papers.append(Paper(title='Quantum calibration control',abstract='Quantum calibration control.',authors=[],url='https://arxiv.org/abs/2401.12345'))
        self.assertEqual(pdf_indices(papers,3),[4])
        bad=papers[-1].model_copy(update={'full_text_url':'https://127.0.0.1/private'})
        self.assertEqual(pdf_availability(bad),'source_not_allowed')
        execution=JobExecution(uuid4(),[],AsyncMock());execution.agent_budget=True
        token=current_execution.set(execution)
        doc={'id':'D5','chunks':[{'id':'C5','text':'Measured calibration controls.','kind':'paragraph'}],
             'file_hash':'hash','url':'https://arxiv.org/pdf/2401.12345','total_pages':1,'partial':False,'license':'unspecified'}
        try:
            with patch('app.fulltext.document',AsyncMock(return_value=doc)) as loader:
                result=await enrich(SimpleNamespace(),papers,['v1','v2','v3','v4','v5'],'quantum',[1.,0.])
                loader.assert_awaited_once_with(papers[4],'v5')
        finally:current_execution.reset(token)
        self.assertEqual(result['documents'][4]['paper_id'],'P5')
        self.assertEqual(result['documents'][4]['document_id'],'D5')
        self.assertEqual([row['status'] for row in result['documents'][:4]],['no_pdf_link']*4)

    async def test_empty_body_pool_is_visible_before_and_after_a_search(self):
        tools=ResearchTools(JobExecution(uuid4(),[],AsyncMock()),SNAPSHOT,[])
        self.assertFalse(tools.availability()['body_search_available'])
        self.assertEqual(tools.paper_rows()[0]['body_chunk_count'],0)
        self.assertNotIn("search_document_evidence",[d["name"] for d in tools.definitions()])
        from app.research_tools import ToolAction
        result=await tools.call(ToolAction(tool='search_document_evidence',arguments={'query':'mechanism'},reason='Check body availability'))
        self.assertFalse(result['availability']['body_search_available'])
        self.assertTrue(result['warnings'])
