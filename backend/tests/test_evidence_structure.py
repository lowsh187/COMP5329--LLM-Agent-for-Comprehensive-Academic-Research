import unittest
from app.evidence_chunks import chunk_document,quote_spans
from app.evidence_chunks import category
from app.evidence_selection import select


def element(page,text,section='5 Framework Architecture',kind='paragraph',start=0):
    return dict(page=page,text=text,kind=kind,start=start,end=start+len(text),id=f'p{page}-{start}',section_path=[section],bbox=[0,0,100,100])


class EvidenceStructureTest(unittest.TestCase):
    def test_related_work_evaluation_subsection_is_background_not_experimental_results(self):
        self.assertEqual(category(['2 Related Work','2.4 Benchmarks and evaluation']),'background')

    def test_cross_page_continuation_skips_table_and_retains_exact_sources(self):
        left=element(7,'The evidence pipeline requires calibration and')
        table=element(8,'Target | Method\nA | B','5 Framework Architecture','table')
        right=element(8,'control. These requirements must be independently validated.',start=100)
        payload={'elements':[left,table,right]}
        chunks=chunk_document(payload,'test')
        joined=next(c for c in chunks if c['page']==7)
        self.assertIn('calibration and control.',joined['text'])
        self.assertEqual(joined['page_end'],8)
        self.assertEqual([s['page'] for s in joined['source_spans']],[7,8])
        excerpt='calibration and control'
        start=joined['text'].index(excerpt)
        spans=quote_spans(joined,start,start+len(excerpt))
        self.assertEqual([s['page'] for s in spans],[7,8])
        self.assertEqual(spans[1]['start'],100)

    def test_no_merge_across_sections_and_no_broken_word_chunk_starts(self):
        chunks=chunk_document({'elements':[element(1,'A sentence about evidence. '*160),
            element(2,'continued text that belongs to a different section.','7 Limitations')]},'test')
        self.assertTrue(all(c['page']==c['page_end'] for c in chunks))
        for c in chunks:
            self.assertLessEqual(len(c['text']),1800)
            self.assertTrue(c['text'].startswith(('A sentence','continued')))

    def test_selection_rejects_irrelevance_redundancy_and_respects_budget(self):
        rows=[dict(id=str(i),paper_id='P1',text=text,category=category,section_path=[category],kind='paragraph')
              for i,text,category in [(1,'Abstract summary of cybersecurity research.','abstract'),
                                     (2,'Method architecture permission contracts.','methods'),
                                     (3,'Limitations and evaluation assumptions.','limitations'),
                                     (4,'Unrelated cooking recipes.','body')]]
        result=select(rows,[[1.,0.],[.7,.7],[.6,-.8],[-1.,0.]],[1.,0.],{},[[1.,0.]],budget=100,limit=6)
        ids=[x['id'] for x in result['selected_chunks']]
        self.assertNotIn('1',ids)
        self.assertNotIn('4',ids)
        self.assertIn('2',ids)
        self.assertLessEqual(result['selection']['context_characters'],100)
        self.assertEqual(result,select(rows,[[1.,0.],[.7,.7],[.6,-.8],[-1.,0.]],[1.,0.],{},[[1.,0.]],budget=100,limit=6))

    def test_references_never_fill_missing_slots(self):
        row=dict(id='ref',paper_id='P1',text='References bibliography',category='references',kind='paragraph')
        result=select([row],[[1.,0.]],[1.,0.],{},[],budget=100)
        self.assertEqual(result['selected_chunks'],[])

    def test_table_chunks_keep_whole_rows_and_headers(self):
        row='Metric: precision | Dataset: a corpus | Value: 0.93\n'
        e=element(1,row*80,kind='table')
        chunks=chunk_document({'elements':[e]},'table')
        self.assertGreater(len(chunks),1)
        for chunk in chunks:
            self.assertTrue(chunk['text'].startswith('Metric:'))
            self.assertTrue(chunk['text'].endswith('\n'))
            self.assertEqual(chunk['kind'],'table')
