"""Small subprocess entry point for deterministic PDF crops."""
import sys
import json

if __name__=='__main__':
    import pdfplumber
    page_no=int(sys.argv[2]);box=json.loads(sys.argv[3])
    if not 1<=page_no<=40 or len(box)!=4:raise ValueError('Invalid crop')
    with pdfplumber.open(sys.argv[1]) as doc:
        image=doc.pages[page_no-1].crop(tuple(box)).to_image(resolution=150).original
        image.save(sys.stdout.buffer,format='PNG')
