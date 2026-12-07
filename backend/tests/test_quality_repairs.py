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

    def test_keyword_overlap_does_not_close_an_opposite_direction_gap(self):
        query = "generation of calibrated feedback for programming"
        wrong = [Paper(
            title=f"Detection and prevention of flawed programming feedback {index}",
            abstract="We discuss generation of calibrated feedback for programming while screening existing feedback.",
            authors=[], url=f"https://example.invalid/screen/{index}",
        ) for index in range(2)]
        rows = gap_rows(wrong, "calibrated programming feedback", [query], "missing_recent_work")
        self.assertTrue(all(row["gap_eligible"] and row["matched_queries"] == [0] for row in rows))
        self.assertTrue(all(row["coverage_decisions"] == ["direction_mismatch"] for row in rows))
        self.assertFalse(sufficient(rows, 1))
        ambiguous = wrong[0].model_copy(update={"title": "Detection of generated programming feedback"})
        row = gap_rows([ambiguous], "calibrated programming feedback", [query], "missing_recent_work")[0]
        self.assertEqual(row["coverage_decisions"], ["direction_ambiguous"])
        direct = [Paper(
            title=f"Generation of calibrated feedback for programming {index}",
            abstract="We generate calibrated feedback for programming assignments.",
            authors=[], url=f"https://example.invalid/generate/{index}",
        ) for index in range(2)]
        self.assertFalse(sufficient(gap_rows([*wrong, direct[0]], "calibrated programming feedback", [query], "missing_recent_work"), 1))
        self.assertTrue(sufficient(gap_rows(direct, "calibrated programming feedback", [query], "missing_recent_work"), 1))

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
                self.assertEqual(len(client.sent),0 if attempt else 10)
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
        self.assertEqual(result['omitted_ids'], ['P1', 'P2', 'P3'])
        continuation = result['continuation']
        self.assertEqual(continuation['return_bytes'], 16000)
        page = await tools.call(ToolAction(tool=continuation['tool'], arguments=continuation['arguments'],
                                          reason='Continue the requested read', return_bytes=continuation['return_bytes']))
        self.assertEqual([item['id'] for item in page['items']], ['P1'])
        self.assertEqual(page['omitted_ids'], ['P2', 'P3'])

    async def test_oversized_utf8_read_preserves_unread_status_and_cursor_scope(self):
        from app.research_tools import ToolAction

        papers = [{"title": "Calibration", "abstract": text, "url": "https://example.invalid/paper"}
                  for text in ("校准🧪" * 3000, "校准🧪" * 130)]
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), {"snapshot_id": "utf8", "papers": papers}, [])
        command = ToolAction(tool="read_papers", arguments={"ids": ["P1", "P2"]}, reason="Read both abstracts", return_bytes=1024)
        initial = await tools.call(command)
        cursor = initial["continuation"]["arguments"]
        with self.assertRaisesRegex(ValueError, "Continuation"):
            await tools.call(ToolAction(tool="search_library", arguments=cursor, reason="Use a cursor with the wrong tool"))
        original_pool = tools.pool_version
        tools.pool_version = "different-snapshot"
        with self.assertRaisesRegex(ValueError, "Continuation"):
            await tools.call(command.model_copy(update={"arguments": cursor}))
        tools.pool_version = original_pool

        resumed = await tools.call(command.model_copy(update={"arguments": cursor, "return_bytes": 16000}))
        self.assertEqual(resumed["oversized_ids"], ["P1"])
        self.assertEqual(resumed["omitted_ids"], ["P1", "P2"])
        follow = command.model_copy(update={"arguments": resumed["continuation"]["arguments"], "return_bytes": 16000})
        last = await tools.call(follow)
        self.assertEqual(last["items"][0]["abstract"], papers[1]["abstract"])
        self.assertEqual(last["omitted_ids"], ["P1"])
        self.assertFalse(last["continuation"]["complete"])
        self.assertNotIn("arguments", last["continuation"])
        self.assertLessEqual(len(json.dumps(initial, ensure_ascii=False).encode()), 1024)
        self.assertLessEqual(len(json.dumps(last, ensure_ascii=False).encode()), 16000)
        self.assertEqual((await tools.call(follow))["status"], "repeated_action")

    async def test_search_cursor_resumes_the_original_query_and_limit(self):
        from app.research_tools import ToolAction

        papers = [{"title": f"Calibration {index}", "abstract": "分析" * 160, "url": "https://example.invalid/paper"}
                  for index in range(4)]
        tools = ResearchTools(JobExecution(uuid4(), [], AsyncMock()), {"snapshot_id": "search", "papers": papers}, [])
        command = ToolAction(tool="search_library", arguments={"query": "calibration", "limit": 3},
                             reason="Locate relevant sources", return_bytes=1024)
        first = await tools.call(command)
        cursor = first["continuation"]
        self.assertTrue(first["truncated"])
        self.assertEqual(cursor["tool"], "search_library")
        following = await tools.call(command.model_copy(update={
            "arguments": cursor["arguments"], "return_bytes": 16000,
        }))
        self.assertEqual([row["id"] for row in first["items"] + following["items"]], ["P1", "P2", "P3"])
        self.assertTrue(following["continuation"]["complete"])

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
