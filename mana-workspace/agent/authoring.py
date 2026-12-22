"""Common Office/PDF authoring operations; edits always produce a new file."""
import html
import io
import json
import math
import re
import zipfile
from pathlib import Path

def check_package(path):
    path=Path(path)
    if not path.is_file():raise ValueError('Document does not exist. For generated attachments use @artifact/<artifact.name> from the tool result.')
    if path.stat().st_size>32*1024**2:raise ValueError('Document must be at most 32 MiB')
    if path.suffix in ('.docx','.xlsx','.pptx'):
        with zipfile.ZipFile(path) as z:
            entries=z.infolist()
            if len(entries)>10000 or sum(x.file_size for x in entries)>128*1024**2:raise ValueError('Expanded document too large')
            if any('vbaproject' in x.filename.lower() for x in entries):raise ValueError('Macro-enabled documents are unsupported')

def text(value):return str(value)[:100000]

def blocks(spec):
    result=spec.get('blocks',[])
    if not isinstance(result,list) or len(result)>500:raise ValueError('blocks must be an array of at most 500 entries')
    return result

def docx_blocks(doc,items):
    from docx.shared import Inches
    for block in items:
        kind=block.get('type','paragraph')
        if kind=='heading':doc.add_heading(text(block.get('text','')),level=max(0,min(4,int(block.get('level',1)))))
        elif kind in ('paragraph','bullet'):doc.add_paragraph(text(block.get('text','')),style='List Bullet' if kind=='bullet' else None)
        elif kind=='page_break':doc.add_page_break()
        elif kind=='image':doc.add_picture(block['path'],width=Inches(min(6,float(block.get('width_inches',5)))))
        elif kind=='table':
            rows=block['rows']
            if not rows or len(rows)>200 or max(map(len,rows))>30:raise ValueError('Table exceeds 200 rows/30 columns')
            table=doc.add_table(rows=0,cols=max(map(len,rows)));table.style='Light Shading Accent 1'
            for values in rows:
                cells=table.add_row().cells
                for i,v in enumerate(values):cells[i].text=text(v)
        else:raise ValueError('Unknown document block '+kind)

def pdf_blocks(path,spec):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    styles=getSampleStyleSheet()
    for style in styles.byName.values():style.fontName='STSong-Light';style.wordWrap='CJK'
    story=[]
    for b in ([dict(type='heading',text=spec['title'],level=0)] if spec.get('title') else [])+blocks(spec):
        kind=b.get('type','paragraph')
        if kind in ('heading','paragraph','bullet'):
            style=styles['Heading1'] if kind=='heading' else styles['BodyText']
            value=('• ' if kind=='bullet' else '')+text(b.get('text',''))
            story.extend([Paragraph(html.escape(value).replace('\n','<br/>'),style),Spacer(1,8)])
        elif kind=='page_break':story.append(PageBreak())
        elif kind=='image':
            im=Image(b['path']);im._restrictSize(450,500);story.append(im)
        elif kind=='table':
            rows=b['rows']
            if not rows or len(rows)>200 or max(map(len,rows))>20:raise ValueError('PDF table too large')
            n=max(map(len,rows));data=[[Paragraph(html.escape(text(v)),styles['BodyText']) for v in row] for row in rows]
            table=Table(data,colWidths=[450/n]*n,repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5efe7')),('GRID',(0,0),(-1,-1),.5,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP')]))
            story.extend([table,Spacer(1,12)])
        else:raise ValueError('Unsupported PDF block')
    if not story:story=[Paragraph(' ',styles['BodyText'])]
    SimpleDocTemplate(str(path),title=text(spec.get('title','')),leftMargin=60,rightMargin=60).build(story)

def add_slide(prs,spec):
    from pptx.util import Inches,Pt
    from pptx.dml.color import RGBColor
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    title=slide.shapes.add_textbox(Inches(.6),Inches(.3),Inches(12),Inches(.7))
    title.text_frame.text=text(spec.get('title',''))
    title.text_frame.paragraphs[0].font.size=Pt(30)
    title.text_frame.paragraphs[0].font.bold=True
    body=slide.shapes.add_textbox(Inches(.7),Inches(1.25),Inches(11.8),Inches(5.3))
    items=spec.get('bullets',spec.get('text','').split('\n'))
    if not isinstance(items,list) or len(items)>30:raise ValueError('Slides support up to 30 text entries')
    for i,value in enumerate(items):
        p=body.text_frame.paragraphs[0] if i==0 else body.text_frame.add_paragraph()
        p.text=text(value);p.font.size=Pt(20)
    if spec.get('image'):slide.shapes.add_picture(spec['image'],Inches(7.0),Inches(1.6),width=Inches(5))
    if 'table' in spec:
        data=spec['table'];rows=len(data);cols=max(map(len,data))
        if rows>20 or cols>12:raise ValueError('Slide table too large')
        t=slide.shapes.add_table(rows,cols,Inches(.7),Inches(2),Inches(11.8),Inches(4)).table
        for r,row in enumerate(data):
            for c,v in enumerate(row):t.cell(r,c).text=text(v)
    if 'chart' in spec:
        chart=spec['chart'];data=CategoryChartData();data.categories=chart['categories']
        for series in chart['series']:data.add_series(series['name'],series['values'])
        slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,Inches(.8),Inches(2),Inches(11.5),Inches(4.5),data)
    return slide

def create(path,spec):
    path=Path(path);suffix=path.suffix.lower()
    if suffix=='.docx':
        from docx import Document
        doc=Document()
        if spec.get('title'):doc.add_heading(text(spec['title']),0)
        docx_blocks(doc,blocks(spec));doc.save(path)
    elif suffix=='.pdf':pdf_blocks(path,spec)
    elif suffix=='.xlsx':
        from openpyxl import Workbook
        from openpyxl.styles import Font,PatternFill
        from openpyxl.chart import BarChart,Reference
        from openpyxl.workbook.properties import CalcProperties
        wb=Workbook();wb.remove(wb.active)
        sheets=spec.get('sheets',[dict(name='Sheet1',rows=[])])
        if not isinstance(sheets,list) or not 1<=len(sheets)<=30:raise ValueError('Use 1..30 sheets')
        for sheet in sheets:
            ws=wb.create_sheet(text(sheet.get('name','Sheet'))[:31])
            rows=sheet.get('rows',[])
            if len(rows)>10000 or any(len(r)>200 for r in rows):raise ValueError('Sheet exceeds 10000 rows/200 columns')
            for row in rows:ws.append(row)
            for cell in ws[1]:cell.font=Font(bold=True);cell.fill=PatternFill('solid',fgColor='E5EFE7')
            ws.freeze_panes=sheet.get('freeze','A2');ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                letter=col[0].column_letter;ws.column_dimensions[letter].width=min(60,max(12,max(len(str(c.value or '')) for c in col[:300])+2))
            if sheet.get('chart'):
                c=sheet['chart'];chart=BarChart();chart.title=text(c.get('title',''))
                chart.add_data(Reference(ws,min_col=int(c.get('value_col',2)),min_row=1,max_row=min(ws.max_row,1000)),titles_from_data=True)
                chart.set_categories(Reference(ws,min_col=1,min_row=2,max_row=min(ws.max_row,1000)));ws.add_chart(chart,'G2')
        wb.calculation=CalcProperties(calcId=191029,fullCalcOnLoad=True);wb.save(path)
    elif suffix=='.pptx':
        from pptx import Presentation
        from pptx.util import Inches
        prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
        slides=spec.get('slides',[])
        if not isinstance(slides,list) or not 1<=len(slides)<=100:raise ValueError('Use 1..100 slides')
        for slide in slides:add_slide(prs,slide)
        prs.save(path)
    elif suffix in ('.txt','.md','.csv','.json','.html'):
        content=spec.get('content','')
        if suffix=='.json' and not isinstance(content,str):content=json.dumps(content,ensure_ascii=False,indent=2)
        if not isinstance(content,str) or len(content)>1000000:raise ValueError('Text content must be at most 1M characters')
        path.write_text(content,encoding='utf-8')
    else:raise ValueError('Supported output formats: docx, xlsx, pptx, pdf, txt, md, csv, json, html')
    return dict(format=suffix[1:])

def paragraphs(doc):
    result=list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:result.extend(cell.paragraphs)
    return result

def replace_runs(paragraph,old,new):
    # Inspect original strings only; a replacement may itself contain old text.
    value=paragraph.text;hits=value.count(old)
    if not hits:return 0
    runs=list(paragraph.runs)
    if sum(r.text.count(old) for r in runs)==hits:
        for run in runs:run.text=run.text.replace(old,new)
    elif runs:
        # Cross-run replacement retains paragraph style and first-run formatting.
        runs[0].text=value.replace(old,new)
        for run in runs[1:]:run.text=''
    else:paragraph.text=value.replace(old,new)
    return hits

def page_index(value,count):
    if type(value) is not int or not 1<=value<=count:raise ValueError('PDF pages are 1-based and must exist')
    return value-1

def edit(source,path,operations):
    source=Path(source);path=Path(path);check_package(source);suffix=source.suffix.lower();count=0
    if suffix=='.docx':
        from docx import Document
        doc=Document(source)
        for op in operations:
            if op['op']=='append':docx_blocks(doc,op['blocks']);count+=1
            elif op['op']=='replace_text':
                old=op['old'];new=op['new']
                if not old:raise ValueError('old text cannot be empty')
                hits=sum(replace_runs(p,old,new) for p in paragraphs(doc))
                if not hits:raise ValueError('Text not found')
                count+=hits
            elif op['op']=='set_table_cell':
                doc.tables[int(op['table'])].cell(int(op['row']),int(op['column'])).text=text(op['text']);count+=1
            else:raise ValueError('Unknown DOCX edit')
        doc.save(path)
    elif suffix=='.xlsx':
        from openpyxl import load_workbook
        wb=load_workbook(source)
        for op in operations:
            if op['op']=='add_sheet':wb.create_sheet(op['sheet']);count+=1;continue
            ws=wb[op.get('sheet',wb.sheetnames[0])]
            if op['op']=='set_cells':
                for address,value in op['cells'].items():
                    if not re.fullmatch('[A-Z]{1,3}[1-9][0-9]{0,5}',address):raise ValueError('Invalid cell address')
                    ws[address]=value;count+=1
            elif op['op']=='append_rows':
                for row in op['rows']:ws.append(row);count+=1
            else:raise ValueError('Unknown XLSX edit')
        wb.save(path)
    elif suffix=='.pptx':
        from pptx import Presentation
        prs=Presentation(source)
        for op in operations:
            if op['op']=='add_slide':add_slide(prs,op['slide']);count+=1
            elif op['op']=='replace_text':
                if not op['old']:raise ValueError('old text cannot be empty')
                hits=0
                for slide in prs.slides:
                    for shape in slide.shapes:
                        if shape.has_text_frame:
                            for p in shape.text_frame.paragraphs:
                                hits+=replace_runs(p,op['old'],op['new'])
                if not hits:raise ValueError('Text not found')
                count+=hits
            elif op['op']=='set_text':
                prs.slides[int(op['slide'])].shapes[int(op['shape'])].text_frame.text=op['text'];count+=1
            else:raise ValueError('Unknown PPTX edit')
        prs.save(path)
    elif suffix=='.pdf':
        from pypdf import PdfReader,PdfWriter
        from reportlab.pdfgen.canvas import Canvas
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
        pages=list(PdfReader(source).pages)
        for op in operations:
            if op['op']=='select_pages':
                indices=op['pages']
                if not indices or any(type(i) is not int or not 1<=i<=len(pages) for i in indices):raise ValueError('Pages are 1-based')
                pages=[pages[i-1] for i in indices]
            elif op['op']=='rotate':
                degrees=int(op['degrees'])
                if degrees%90:raise ValueError('Rotation must be a multiple of 90')
                for i in op.get('pages',list(range(1,len(pages)+1))):pages[page_index(i,len(pages))].rotate(degrees)
            elif op['op']=='add_text':
                page=pages[page_index(op.get('page',1),len(pages))];buffer=io.BytesIO()
                c=Canvas(buffer,pagesize=(float(page.mediabox.width),float(page.mediabox.height)))
                c.setFont('STSong-Light',int(op.get('font_size',12)));c.drawString(float(op.get('x',50)),float(op.get('y',50)),op['text']);c.save()
                page.merge_page(PdfReader(buffer).pages[0])
            else:raise ValueError('PDF edits support select_pages, rotate, add_text; existing text is not reflowed')
            count+=1
        writer=PdfWriter()
        for p in pages:writer.add_page(p)
        with path.open('wb') as f:writer.write(f)
    else:
        value=source.read_text(encoding='utf-8-sig')
        for op in operations:
            if op['op']=='replace_text':
                if not op['old'] or op['old'] not in value:raise ValueError('Text not found')
                value=value.replace(op['old'],op['new']);count+=1
            elif op['op']=='append':value+=op['text'];count+=1
            else:raise ValueError('Unknown text edit')
        path.write_text(value,encoding='utf-8')
    return dict(edits=count,source_preserved=True)

def inspect(path):
    path=Path(path);check_package(path);suffix=path.suffix
    if suffix=='.docx':
        from docx import Document
        doc=Document(path)
        return dict(paragraphs=[p.text for p in doc.paragraphs][:200],
                    tables=[[[c.text for c in r.cells] for r in t.rows][:100] for t in doc.tables][:20])
    if suffix=='.xlsx':
        from openpyxl import load_workbook
        wb=load_workbook(path,read_only=True,data_only=False)
        try:return dict(sheets=[dict(name=ws.title,rows=list(ws.iter_rows(min_row=1,max_row=min(ws.max_row,100),max_col=min(ws.max_column,30),values_only=True))) for ws in wb.worksheets[:30]],formulas='preserved; recalculated when opened in a spreadsheet application')
        finally:wb.close()
    if suffix=='.pptx':
        from pptx import Presentation
        prs=Presentation(path)
        return dict(slides=[dict(number=i+1,shapes=[dict(index=j,text=s.text) for j,s in enumerate(sl.shapes) if s.has_text_frame]) for i,sl in enumerate(prs.slides)][:100])
    if suffix=='.pdf':
        from pypdf import PdfReader
        r=PdfReader(path);return dict(pages=len(r.pages),text=[p.extract_text()[:8000] for p in r.pages[:5]])
    return dict(content=path.read_text(encoding='utf-8-sig')[:32000])
