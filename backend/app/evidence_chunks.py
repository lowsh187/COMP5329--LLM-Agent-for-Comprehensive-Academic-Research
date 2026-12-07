"""Structure-aware blocks with deterministic, reversible multi-page source spans."""
import re
from app.research_store import object_id

CHUNK_VERSION = "section-paragraph-table-rows-spans-v3"


def category(path):
    title = ' '.join(path).casefold()
    if any(re.search(r'\brelated work\b',p.casefold()) for p in path):return 'background'
    for name, pattern in [('references',r'references|bibliography'),('abstract',r'abstract|front matter'),
        ('limitations',r'limitation|boundar|challenge|discussion'),('methods',r'method|architect|framework|design|implementation'),
        ('results',r'result|experiment|evaluation'),('conclusion',r'conclusion'),('background',r'introduction|related work')]:
        if re.search(pattern,title): return name
    return 'body'


def quote_spans(chunk, start, end):
    spans=[]
    for span in chunk.get('source_spans',[]):
        a,b=max(start,span['chunk_start']),min(end,span['chunk_end'])
        if a<b:
            spans.append({**span,'start':span['start']+a-span['chunk_start'],
                          'end':span['start']+b-span['chunk_start'],'chunk_start':a-start,'chunk_end':b-start})
    return spans


def can_continue(left,right):
    if left['kind']!='paragraph' or right['kind']!='paragraph' or left['section_path']!=right['section_path']:
        return False
    if right['page']!=left['page']+1 or len(left['text'])+len(right['text'])>6000:
        return False
    if category(left['section_path'])=='references':return False
    return bool(re.search(r'[a-z,;:\-]$',left['text'])) and bool(re.match(r'^[a-z]',right['text']))


def chunk_document(payload,document_id,max_chars=1800):
    elements=payload.get('elements') or [dict(id=f"p{p['page']}",kind='paragraph',text=p['text'],page=p['page'],
        start=0,end=len(p['text']),section_path=['Body'],bbox=None) for p in payload['pages']]
    groups=[]
    for element in elements:
        if element['kind']=='heading': continue
        previous = next((group for group in reversed(groups) if group[-1]['kind']=='paragraph'),None)
        if previous and can_continue(previous[-1],element): previous.append(element)
        elif (groups and groups[-1][-1]['kind']==element['kind']=='paragraph'
              and groups[-1][-1]['page']==element['page'] and groups[-1][-1]['section_path']==element['section_path']
              and sum(len(x['text'])+1 for x in groups[-1])+len(element['text'])<=1600):
            groups[-1].append(element)
        else: groups.append([element])
    chunks=[]
    for group in groups:
        text,spans='',[]
        for element in group:
            if text: text+=' '
            a=len(text);text+=element['text']
            spans.append({"page":element['page'],"start":element['start'],"end":element['end'],
                "chunk_start":a,"chunk_end":len(text),"element_id":element['id'],"bbox":element.get('bbox')})
        if len(text.strip())<40: continue
        # Break at sentence/word boundaries; overlap full trailing sentences when possible.
        start=0
        while start<len(text):
            end=min(start+max_chars,len(text))
            if end<len(text):
                if group[0]['kind']=='table' and text.rfind('\n',start,end)>start:
                    end=text.rfind('\n',start,end)+1
                else:
                    points=[m.end() for m in re.finditer(r'[.!?](?:\s+|$)',text[start:end]) if m.end()>=max_chars//2]
                    end=start+points[-1] if points else text.rfind(' ',start+max_chars//2,end)
                if end<=start: end=min(start+max_chars,len(text))
            part=text[start:end]
            origin={"source_spans":spans}
            sources=quote_spans(origin,start,end)
            identity=f"{document_id}/{group[0]['id']}/{start}/{end}/{CHUNK_VERSION}"
            chunks.append({"id":str(object_id('fulltext-chunk',identity)),"document_id":document_id,
                "page":sources[0]['page'],"page_end":sources[-1]['page'],"start":0,"end":len(part),"text":part,
                "source_spans":sources,"section_path":group[0]['section_path'],"category":category(group[0]['section_path']),
                "kind":group[0]['kind'],"coordinate_system":"chunk-local-v2"})
            if end==len(text):break
            if group[0]['kind']=='table':start=end;continue
            sentences=list(re.finditer(r'[.!?]\s+',text[start:end]))
            overlap=start+sentences[-2].end() if len(sentences)>1 else end
            start=overlap if 0<end-overlap<=300 else end
    return chunks
