import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx

from app import fulltext, fulltext_store, job_store, rag_store
from app.models import Paper
from app.pipeline import audit_claims
from app.claim_ledger import build_claim_ledger


def paper():
    return Paper(title="Cybersecurity intrusion detection evaluation", abstract="An abstract.", authors=[],
                 url="https://arxiv.org/abs/2401.12345v2")


def pdf_fixture(path, text="Cybersecurity intrusion detection evaluation. Experiments report bounded evidence. " * 40):
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text:
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(("BT /F1 12 Tf 20 760 Td (" + text + ") Tj ET").encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


class FulltextTest(unittest.IsolatedAsyncioTestCase):
    async def test_url_discovery_and_network_boundaries(self):
        self.assertEqual(fulltext.source_url(paper()), "https://arxiv.org/pdf/2401.12345v2")
        for url in ("http://arxiv.org/pdf/1", "https://127.0.0.1/a", "https://arxiv.org.evil.test/a",
                    "https://user:password@arxiv.org/a", "https://arxiv.org/a?api_key=secret"):
            with self.assertRaises(fulltext.FulltextUnavailable):
                await fulltext.validate_url(url)
        with patch.object(asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=[(2,1,6,"",("127.0.0.1",443))])):
            with self.assertRaisesRegex(fulltext.FulltextUnavailable, "non_public"):
                await fulltext.validate_url("https://arxiv.org/pdf/1")

    async def test_redirect_revalidated_size_and_pdf_format(self):
        original = httpx.AsyncClient
        for response, expected in [
            (httpx.Response(302, headers={"location": "https://127.0.0.1/secret"}), "source_not_allowed"),
            (httpx.Response(200, headers={"content-length": str(fulltext.MAX_BYTES + 1)}), "too_large"),
            (httpx.Response(200, content=b"<html>not a PDF</html>"), "not_pdf")]:
            async def validate(url):
                if url.startswith("https://127."):
                    raise fulltext.FulltextUnavailable("source_not_allowed")
            with patch("app.fulltext.validate_url", side_effect=validate), patch("app.fulltext.httpx.AsyncClient",
                    side_effect=lambda **kwargs: original(transport=httpx.MockTransport(lambda request: response), **kwargs)):
                with self.assertRaisesRegex(fulltext.FulltextUnavailable, expected):
                    await fulltext.download("https://arxiv.org/pdf/1")

    async def test_pdf_parser_chunk_offsets_and_scans(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            pdf_fixture(path)
            parsed = await fulltext.parse_pdf(path)
            self.assertEqual(parsed["status"], "parsed")
            self.assertTrue(fulltext.matches_paper(paper(), parsed["pages"]))
            chunks = fulltext.chunk_pages(parsed["pages"], "test-document")
            self.assertGreater(len(chunks), 1)
            for chunk in chunks:
                self.assertEqual(chunk["text"], parsed["pages"][0]["text"][chunk["start"]:chunk["end"]])
                self.assertLessEqual(len(chunk["text"]), 1800)
            self.assertEqual(chunks, fulltext.chunk_pages(parsed["pages"], "test-document"))
            pdf_fixture(path, "")
            self.assertEqual((await fulltext.parse_pdf(path))["status"], "needs_ocr")
            path.write_bytes(b"not a PDF")
            self.assertEqual((await fulltext.parse_pdf(path))["status"], "parse_failed")

    async def test_bounded_context_and_abstract_fallback(self):
        chunks = fulltext.chunk_pages([{"page":1,"text":"Evidence sentence. "*800}], "test")
        document = {"chunks":chunks,"id":"doc","file_hash":"hash","url":"https://arxiv.org/pdf/1",
                    "total_pages":1,"partial":False,"license":"unspecified"}
        client = type("Client", (), {"embedding_model":"test", "embed_texts":AsyncMock(side_effect=lambda texts,**kw:[[1.,0.]]*len(texts))})()
        with patch("app.fulltext.document", AsyncMock(side_effect=[document, fulltext.FulltextUnavailable("no_pdf_link")])), \
             patch("app.fulltext.profile_for", return_value=("profile",{})), patch("app.fulltext_store.link_vectors", AsyncMock()):
            result = await fulltext.enrich(client,[paper(),paper()],["a","b"],"query",[1.,0.])
        self.assertEqual(len(result["selected_chunks"]),1)  # Identical embeddings are now deduplicated.
        self.assertEqual(result["documents"][1]["fallback"],"abstract")
        self.assertLess(len(fulltext.context(result)),12000)

    async def test_claim_must_match_selected_chunk_and_paper(self):
        chunk = {"id":str(uuid4()),"paper_id":"P1","text":"Exact source evidence.","start":100,"page":4}
        claim = "An empirical claim."
        row = {"claim":claim,"supported":True,"paper_id":"P1","chunk_id":chunk["id"],"excerpt":"source evidence"}
        llm = type("Client", (), {"complete_json":AsyncMock(return_value={"claims":[row]})})()
        result = await audit_claims(llm,claim,"context",[paper()],fulltext_chunks=[chunk])
        self.assertEqual(result[0].evidence_scope,"fulltext")
        self.assertEqual(result[0].source_start,106)
        location = build_claim_ledger(claim, [paper()], result, "completed", "frozen").entries[0].source
        self.assertEqual((location.scope, location.chunk_id, location.page), ("fulltext", chunk["id"], 4))
        self.assertEqual((location.start, location.end), (106, 121))
        for changed in ({"chunk_id":str(uuid4())},{"paper_id":"P2"},{"excerpt":"invented evidence"}):
            llm.complete_json.return_value = {"claims":[{**row,**changed}]}
            self.assertEqual((await audit_claims(llm,claim,"context",[paper()],fulltext_chunks=[chunk]))[0].status,"needs_verification")

    async def test_ocr_is_not_automatically_verified_and_quote_maps_to_its_actual_page(self):
        from app.evidence_chunks import chunk_document
        from test_evidence_structure import element
        chunks=chunk_document({'elements':[element(7,'The research system needs calibration and'),
            element(8,'control. These requirements should be validated independently.')]},str(uuid4()))
        chunk={**chunks[0],'paper_id':'P1'}
        claim='A claim.'
        llm=type('Client',(),{'complete_json':AsyncMock(return_value={'claims':[{'claim':claim,'supported':True,
            'paper_id':'P1','chunk_id':chunk['id'],'excerpt':'control. These requirements'}]})})()
        result=await audit_claims(llm,claim,'context',[paper()],fulltext_chunks=[chunk])
        self.assertEqual(result[0].page,8)
        self.assertEqual(result[0].page_end,8)
        chunk['kind']='figure_ocr'
        result=await audit_claims(llm,claim,'context',[paper()],fulltext_chunks=[chunk])
        self.assertEqual(result[0].status,'needs_verification')


@unittest.skipUnless(os.getenv("RESEARCH_TEST_DATABASE_URL"), "Requires a disposable PostgreSQL database")
class FulltextDatabaseTest(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_cache_vectors_and_immutable_frozen_evidence(self):
        settings = replace(job_store.settings, database_url=os.environ["RESEARCH_TEST_DATABASE_URL"])
        with TemporaryDirectory() as directory, patch.object(job_store,"settings",settings), \
             patch("app.fulltext.settings",replace(settings, fulltext_dir=directory)):
            await job_store.migrate()
            await job_store.migrate()
            publication = paper().model_copy(update={"doi":"10.5555/"+str(uuid4())})
            version = (await rag_store.ingest([publication]))[0]
            path = Path(directory)/"fixture.pdf"
            pdf_fixture(path)
            downloader = AsyncMock(return_value=(path.read_bytes(),"https://arxiv.org/pdf/2401.12345v2"))
            with patch("app.fulltext.download",downloader):
                first = await fulltext.document(publication,version)
                again = await fulltext.document(publication,version)
            self.assertEqual(first,again)
            self.assertEqual(downloader.await_count,1)
            async with job_store.transaction() as connection:
                row = await (await connection.execute("SELECT payload FROM fulltext_chunks WHERE id=%s",(first["chunks"][0]["id"],))).fetchone()
            self.assertEqual(row["payload"]["text"],first["chunks"][0]["text"])
            owner,key = str(uuid4()),str(uuid4())
            pool = await rag_store.save_pool(owner,key,"cybersecurity",[publication],{})
            payload = {"snapshot_id":"rag-"+str(uuid4()),"papers":[publication.model_dump(mode="json")],"query":"cybersecurity",
                       "metadata":{"fulltext":{"selected_chunks":[{**first["chunks"][0],"paper_id":"P1"}]}}}
            await rag_store.publish(owner,key,pool["id"],"test-rank",payload,[publication])
            self.assertEqual(await rag_store.frozen(owner,payload["snapshot_id"]),payload)
            with self.assertRaises(ValueError):
                await rag_store.frozen("other-owner",payload["snapshot_id"])
            from app.models import ClaimEvidence, ResearchResult
            from app.fallback import fallback_evaluation
            from app.research_store import store_run
            from psycopg.types.json import Jsonb
            job_id = uuid4()
            chunk = first["chunks"][0]
            claim = ClaimEvidence(claim="A claim.",status="supported",paper_id="P1",excerpt=chunk["text"][:40],
                evidence_scope="fulltext",fulltext_chunk_id=chunk["id"],page=chunk["page"],source_start=chunk["start"],source_end=chunk["start"]+40,
                page_end=chunk.get('page_end',chunk['page']),
                source_spans=__import__('app.evidence_chunks',fromlist=['quote_spans']).quote_spans(chunk,0,40))
            result = ResearchResult(topic="cybersecurity",papers=[publication],proposal="A claim.",evaluation=fallback_evaluation(),
                claim_evidence=[claim],retrieval_snapshot_id=payload["snapshot_id"],embedding_analysis={"retrieval_database":payload["metadata"]})
            async with job_store.transaction() as connection:
                await connection.execute("INSERT INTO jobs(id,owner,idempotency_key,request,config_version,status) VALUES (%s,%s,%s,%s,'test','succeeded')",
                    (job_id,owner,str(job_id),Jsonb({})))
                await store_run(connection,job_id,result,job_id=job_id)
                saved = await (await connection.execute("SELECT chunk_id FROM fulltext_claim_links WHERE run_id=%s",(job_id,))).fetchone()
                self.assertEqual(str(saved["chunk_id"]),chunk["id"])

            autonomous_metadata = {"fulltext": {"documents": [{"paper_id": "P1", "document_id": first["id"]}]}}
            autonomous_snapshot = {**payload, "snapshot_id": f"rag-{uuid4()}", "metadata": autonomous_metadata}
            await rag_store.publish(owner, key, pool["id"], "autonomous-rank", autonomous_snapshot, [publication])
            autonomous_job_id = uuid4()
            autonomous_result = result.model_copy(update={
                "retrieval_snapshot_id": autonomous_snapshot["snapshot_id"],
                "agent_execution": {"report_quality": {"read_body_ids": [chunk["id"]]}},
                "embedding_analysis": {"retrieval_database": autonomous_metadata},
            })
            async with job_store.transaction() as connection:
                await connection.execute(
                    "INSERT INTO jobs(id,owner,idempotency_key,request,config_version,status) VALUES (%s,%s,%s,%s,'test','succeeded')",
                    (autonomous_job_id,owner,str(autonomous_job_id),Jsonb({})),
                )
                await store_run(connection, autonomous_job_id, autonomous_result, job_id=autonomous_job_id)
                saved = await (await connection.execute(
                    "SELECT chunk_id FROM fulltext_claim_links WHERE run_id=%s", (autonomous_job_id,),
                )).fetchone()
                self.assertEqual(str(saved["chunk_id"]), chunk["id"])
            with self.assertRaisesRegex(ValueError, "outside the frozen evidence"):
                async with job_store.transaction() as connection:
                    unread = autonomous_result.model_copy(update={"agent_execution": {"report_quality": {"read_body_ids": []}}})
                    await store_run(connection, autonomous_job_id, unread, job_id=autonomous_job_id)

            with self.assertRaisesRegex(ValueError,"offsets"):
                async with job_store.transaction() as connection:
                    result.claim_evidence[0].source_end += 1
                    await store_run(connection,job_id,result,job_id=job_id)
