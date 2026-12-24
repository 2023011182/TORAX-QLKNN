"""Render evidence-bound report content to a self-contained Chinese PDF."""
from pathlib import Path
import sys,json,html,re
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/report_tools'))
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT,TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
FONT='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
pdfmetrics.registerFont(TTFont('CN',FONT,subfontIndex=0))
pdfmetrics.registerFontFamily('CN',normal='CN',bold='CN',italic='CN',boldItalic='CN')
styles={
 'title':ParagraphStyle('title',fontName='CN',fontSize=20,leading=29,textColor=colors.HexColor('#17324d'),spaceAfter=18),
 'sub':ParagraphStyle('sub',fontName='CN',fontSize=10,leading=16,textColor=colors.HexColor('#526579'),spaceAfter=12),
 'head':ParagraphStyle('head',fontName='CN',fontSize=14,leading=21,textColor=colors.HexColor('#17324d'),spaceBefore=15,spaceAfter=9,keepWithNext=True),
 'body':ParagraphStyle('body',fontName='CN',fontSize=10.5,leading=16,spaceAfter=8,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='CN',fontSize=8.5,leading=13,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CN',fontSize=8,leading=11,textColor=colors.HexColor('#526579'),spaceAfter=6,wordWrap='CJK')}

def paragraph(s,kind='body'):
    text=html.escape(str(s).replace('\u2212','-')).replace('\n','<br/>')
    supers='\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b'
    mapping=str.maketrans(supers,'0123456789+-')
    text=re.sub('['+supers+']+',lambda m:'<super>'+m.group().translate(mapping)+'</super>',text)
    return Paragraph(text,styles[kind])

def footer(canvas,doc):
    canvas.saveState();canvas.setFont('CN',8);canvas.setFillColor(colors.HexColor('#65768a'))
    canvas.drawString(42,25,'Radial transport / neural closure')
    canvas.drawRightString(A4[0]-42,25,str(doc.page));canvas.restoreState()

def main():
    content=json.loads((ROOT/'coursework2/validated/report_content.json').read_text())
    story=[paragraph(content['title'],'title'),paragraph(content['subtitle'],'sub')]
    for section in content['sections']:
        if section.get('page_break'):story.append(PageBreak())
        story.append(paragraph(section['title'],'head'))
        for text in section.get('paragraphs',[]):story.append(paragraph(text))
        for table in section.get('tables',[]):
            width=A4[0]-84;ratios=table.get('widths',[1]*len(table['rows'][0]));total=sum(ratios)
            data=[[paragraph(v,'cell') for v in row] for row in table['rows']]
            t=Table(data,colWidths=[width*r/total for r in ratios],repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eff6')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#a5b7ca')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d7e0e8')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
            story.extend([t,Spacer(1,9)])
            if table.get('caption'):story.append(paragraph(table['caption'],'small'))
        for item in section.get('figures',[]):
            p=ROOT/item['path']
            image=Image(str(p));ratio=image.imageHeight/image.imageWidth
            image.drawWidth=A4[0]-84;image.drawHeight=image.drawWidth*ratio
            if image.drawHeight>620:image.drawHeight=620;image.drawWidth=620/ratio
            story.extend([KeepTogether([image,paragraph(item['caption'],'small')]),Spacer(1,8)])
        for note in section.get('notes',[]):story.append(paragraph(note,'small'))
    path=ROOT/'coursework2/validated/coursework_report_zh.pdf'
    SimpleDocTemplate(str(path),pagesize=A4,rightMargin=42,leftMargin=42,topMargin=42,bottomMargin=42,title=content['title'],author='Coursework experiment').build(story,onFirstPage=footer,onLaterPages=footer)
    print(path)
if __name__=='__main__':main()
