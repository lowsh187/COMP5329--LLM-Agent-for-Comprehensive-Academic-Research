"""Local layout recovery. All coordinates refer to versioned canonical page text."""
from collections import Counter
import csv
import io
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

LAYOUT_VERSION = "pdfplumber-0.11.11-layout-v3"


def heading(text):
    return bool(re.match(r"^(?:\d+(?:\.\d+)*\s+[A-Z]|Abstract$|References$|Bibliography$|Acknowledg)", text)) and len(text) < 180


def ocr_image(image):
    """Transcription only. OCR confidence is not a truth probability."""
    if not shutil.which("tesseract"):
        return {"status": "ocr_unavailable", "text": "", "words": []}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "crop.png"
        image.save(path)
        try:
            output = subprocess.run(["tesseract", str(path), "stdout", "-l", "eng", "--psm", "11", "tsv"],
                capture_output=True, timeout=12, check=True).stdout.decode("utf-8", errors="replace")
        except (subprocess.SubprocessError, OSError):
            return {"status": "ocr_failed", "text": "", "words": []}
    words = []
    for row in csv.DictReader(io.StringIO(output), delimiter="\t"):
        if row.get("text", "").strip() and float(row.get("conf", -1)) >= 35:
            words.append({"text": row["text"], "confidence": float(row["conf"]),
                "bbox_pixels": [int(row[k]) for k in ("left", "top", "width", "height")]})
    return {"status": "ocr_transcribed" if words else "ocr_empty", "text": " ".join(w["text"] for w in words),
            "words": words, "interpretation": None, "warning": "OCR labels only; edges and numeric chart values are not inferred"}


def ruled_table_rows(page,box):
    """Conservative recovery for horizontal-rule tables with wrapped cells."""
    words=page.crop(box).extract_words()
    if not words:return None
    y0=min(w['top'] for w in words)
    first=sorted([w for w in words if abs(w['top']-y0)<3],key=lambda w:w['x0'])
    columns=[first[0]['x0']]
    for a,b in zip(first,first[1:]):
        if b['x0']-a['x1']>=10:columns.append(b['x0'])
    if not 2<=len(columns)<=8:return None
    first_column=[w for w in words if w['x0']<columns[1]-3]
    ys=sorted(set(round(w['top'],1) for w in first_column))
    heights=[w['bottom']-w['top'] for w in words]
    line_height=sorted(heights)[len(heights)//2]
    rows=[ys[0]]
    for previous,current in zip(ys,ys[1:]):
        first_words=[w for w in first_column if abs(w['top']-current)<2]
        label_start=(len(columns)==3 and first_words and first_words[0]['text'][:1].isupper()
                     and sum(any(abs(w['top']-current)<2 and abs(w['x0']-x)<3 for w in words) for x in columns)>=3)
        if current-previous>line_height*1.35 or label_start:rows.append(current)
    if len(rows)<3:return None
    cells=[[[] for _ in columns] for _ in rows]
    for word in sorted(words,key=lambda w:(round(w['top'],1),w['x0'])):
        col=max(i for i,x in enumerate(columns) if x<=word['x0']+2)
        row=max(i for i,y in enumerate(rows) if y<=word['top']+2)
        cells[row][col].append(word['text'])
    return [[' '.join(cell).replace('- ','') for cell in row] for row in cells]


def recover(path, *, max_pages=40, max_characters=240000, enable_ocr=True):
    import pdfplumber
    pages, all_elements, visuals, sections, warnings = [], [], [], [], []
    remaining, visual_count = max_characters, 0
    current_section = ["Front matter"]
    with pdfplumber.open(path) as pdf:
        total_pages = len(pdf.pages)
        # Detect repeated marginal text before removing it. Preserve substantive body text.
        margins = Counter()
        for page in pdf.pages[:max_pages]:
            for line in page.extract_text_lines(return_chars=False):
                if line["top"] < page.height * .06 or line["bottom"] > page.height * .94:
                    margins[re.sub(r"\d+", "#", line["text"].strip())] += 1
        for index, page in enumerate(pdf.pages[:max_pages], 1):
            if remaining <= 0:
                break
            elements = []
            def add(kind, text, bbox, **metadata):
                text = text.strip()
                if text:
                    elements.append({"kind": kind, "text": text, "bbox": list(bbox), **metadata})

            tables = page.find_tables()
            # Scientific tables often have horizontal rules and no vertical borders.
            if not tables and len(page.horizontal_edges) >= 3:
                tables = page.find_tables({"vertical_strategy": "text", "horizontal_strategy": "lines",
                                           "min_words_vertical": 2, "intersection_tolerance": 8})
            table_boxes = []
            for table in tables[:8]:
                rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in table.extract()]
                if len(rows)<=2 or max((len(row) for row in rows),default=0)>8:
                    rows=ruled_table_rows(page,table.bbox) or rows
                if len(rows) < 2 or max((len(row) for row in rows), default=0) < 2:
                    continue
                if len(rows)<=2 or len(rows[0])>8:
                    warnings.append(f'p{index}: ambiguous table retained as ordinary text')
                    continue
                table_boxes.append(table.bbox)
                header = rows[0]
                # Each row carries its header; never flatten columns without separators.
                text = "\n".join(" | ".join(f"{header[col] or 'column '+str(col+1)}: {value}"
                    for col, value in enumerate(row) if col < len(header)) for row in rows[1:])
                add("table", text, table.bbox, cells=rows, header=header,
                    extraction_warning="Inferred table structure; verify headers, units and merged cells")

            def in_table(line):
                x, y = (line["x0"]+line["x1"])/2, (line["top"]+line["bottom"])/2
                return any(a <= x <= c and b <= y <= d for a,b,c,d in table_boxes)

            lines = page.extract_text_lines(return_chars=True)
            # A persistent central gutter implies a two-column reading order.
            body = [line for line in lines if page.height*.06 < line['top'] < page.height*.94]
            narrow = [line for line in body if line['x1']-line['x0'] < page.width*.48]
            two_columns = len(narrow) > len(body)*.65 and any(line['x0'] > page.width*.5 for line in narrow)
            if two_columns:
                lines.sort(key=lambda line: (0 if line['x0'] < page.width*.48 else 1, line['top'], line['x0']))
            pending, previous, pending_kind = [], None, 'paragraph'
            def flush():
                nonlocal pending,pending_kind
                if not pending:
                    return
                text = " ".join(line['text'].strip() for line in pending)
                bbox = [min(line['x0'] for line in pending),min(line['top'] for line in pending),
                        max(line['x1'] for line in pending),max(line['bottom'] for line in pending)]
                add(pending_kind,text,bbox)
                pending = [];pending_kind='paragraph'
            for line in lines:
                text = line['text'].strip()
                margin = line['top'] < page.height*.06 or line['bottom'] > page.height*.94
                if in_table(line) or (margin and (text.isdigit() or margins[re.sub(r'\d+','#',text)] >= 3)):
                    flush(); previous = None; continue
                if heading(text) or re.match(r'^(?:Figure|Table)\s+\d+[:.]',text):
                    flush()
                    if heading(text):
                        add('heading',text,[line[k] for k in ['x0','top','x1','bottom']]);previous=None
                    else:
                        pending=[line];pending_kind='caption';previous=line
                    continue
                if previous:
                    height = previous['bottom']-previous['top']
                    if (line['top']-previous['bottom'] > height*.6 or abs(line['x0']-previous['x0']) > 16
                        or line['top'] < previous['top']):
                        flush()
                pending.append(line); previous = line
            flush()
            # Keep large embedded figures independently, with optional local OCR.
            for number, picture in enumerate(page.images[:8], 1):
                if (picture['x1']-picture['x0'])*(picture['bottom']-picture['top']) < page.width*page.height*.025:
                    continue
                box = [max(0,picture['x0']),max(0,picture['top']),min(page.width,picture['x1']),min(page.height,picture['bottom'])]
                visual = {"page":index,"bbox":box,"kind":"figure","visual_key":f"p{index}-figure-{number}",
                          "status":"not_ocr_processed","text":"","interpretation":None}
                if enable_ocr and visual_count < 8:
                    try:
                        crop = page.crop(tuple(box)).to_image(resolution=150).original
                        visual.update(ocr_image(crop))
                    except Exception:
                        visual['status'] = 'ocr_failed'
                    visual_count += 1
                visuals.append(visual)
                if visual['text']:
                    add('figure_ocr',visual['text'],box,visual_key=visual['visual_key'],ocr_status=visual['status'])
            elements.sort(key=lambda item: ((0 if item['bbox'][0] < page.width*.48 else 1) if two_columns else 0,item['bbox'][1],item['bbox'][0]))
            page_text = ""
            for number, item in enumerate(elements, 1):
                if remaining <= 0:
                    break
                if item['kind'] == 'heading':
                    title = item['text']
                    if re.match(r'^\d+\.\d+',title):
                        current_section = current_section[:1]+[title]
                    else:
                        current_section = [title]
                    sections.append({"path":list(current_section),"page":index})
                item.update(page=index,id=f"p{index}-e{number}",section_path=list(current_section))
                item['text'] = item['text'][:remaining]
                if page_text:
                    page_text += '\n\n'
                item['start'] = len(page_text)
                page_text += item['text']
                item['end'] = len(page_text)
                remaining -= len(item['text'])
                all_elements.append(item)
            pages.append({"page":index,"text":page_text,"width":page.width,"height":page.height})
            page.close()
    if not enable_ocr:
        warnings.append('figure OCR disabled')
    return {"status":"parsed" if any(p['text'] for p in pages) else "needs_ocr", "pages":pages,
            "elements":all_elements,"visuals":visuals,"sections":sections,"warnings":warnings,
            "total_pages":total_pages,"text_pages":sum(bool(p['text']) for p in pages),
            "partial":total_pages>max_pages or remaining<=0,"parser_version":LAYOUT_VERSION}
