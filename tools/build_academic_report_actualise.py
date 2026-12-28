"""Génère le rapport académique en PDF et Word à partir du contenu partagé."""
from io import BytesIO
from pathlib import Path
import re
import math
import html
import csv
import shutil

from PIL import Image, ImageDraw, ImageFont, ImageOps
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from academic_content_actualise import PAGES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'rapport'
FIG = OUT / 'figures' / 'actualise'
FONT = Path(r'C:\Windows\Fonts')
GREEN = '#086B3D'
DARK = '#24332B'
PALE = '#EEF5F0'
LINE = '#CBD9D0'


def font(size, bold=False):
    return ImageFont.truetype(str(FONT / ('arialbd.ttf' if bold else 'arial.ttf')), size)


def make_figures():
    FIG.mkdir(parents=True, exist_ok=True)
    for target, source in [('avant.png','original.png'), ('seuil.png','gradients.png'),
                           ('masque.png','masque_separation.png'), ('apres.png','annotee.png')]:
        shutil.copyfile(FIG / source, FIG / target)
    im = Image.new('RGB', (1500, 260), 'white')
    d = ImageDraw.Draw(im)
    labels = [('Image', 'couleur'), ('Prétraitement', 'gris / HSV'), ('Segmentation', 'masques'),
              ('Mesures', 'géométrie'), ('Classification', 'formes'), ('Résultat', 'comptage')]
    for i, (a, b) in enumerate(labels):
        x = 12 + i * 250
        d.rounded_rectangle((x, 54, x+220, 198), 15, fill=PALE, outline=GREEN, width=3)
        d.text((x+110, 105), a, font=font(25, True), fill=GREEN, anchor='mm')
        d.text((x+110, 148), b, font=font(22), fill=DARK, anchor='mm')
        if i < 5:
            d.line((x+221, 126, x+247, 126), fill=GREEN, width=4)
            d.polygon([(x+247,126),(x+238,119),(x+238,133)], fill=GREEN)
    im.save(FIG / 'pipeline.png')
    im = Image.new('RGB', (1500, 365), 'white')
    d = ImageDraw.Draw(im)
    for i, (filename, label) in enumerate([('avant.png','Original'), ('seuil.png','Seuillage'),
                                           ('masque.png','Masque'), ('apres.png','Contours')]):
        x = 12 + i*374
        d.text((x+175, 23), label, font=font(24, True), fill=GREEN, anchor='mm')
        src = Image.open(FIG / filename).convert('RGB')
        src = ImageOps.contain(src, (350, 305))
        im.paste(src, (x+(350-src.width)//2, 48+(305-src.height)//2))
    im.save(FIG / 'comparaison.png')
    im = Image.new('RGB', (1500, 580), 'white')
    d = ImageDraw.Draw(im)
    base, top = 495, 62
    d.text((65, 20), 'Nombre d’objets', font=font(23, True), fill=DARK)
    for v in range(0, 13, 2):
        y = base - (base-top)*v/12
        d.line((75, y, 1460, y), fill=LINE, width=2)
        d.text((58, y), str(v), font=font(21), fill=DARK, anchor='rm')
    vals = [3,2,2,4,3,12,6,2,2]
    ids = ['01','02','04','05','06','10','11','17','18']
    for i, (v, label) in enumerate(zip(vals, ids)):
        x = 110 + i*149
        y = base-(base-top)*v/12
        d.rectangle((x, y, x+43, base), fill=GREEN)
        d.rectangle((x+47, y, x+90, base), fill='#4386A4')
        d.text((x+45, y-13), str(v), font=font(20, True), fill=DARK, anchor='mm')
        d.text((x+45, base+25), label, font=font(22), fill=DARK, anchor='mm')
    d.rectangle((1000, 20, 1023, 40), fill=GREEN)
    d.text((1030, 30), 'Référence', font=font(20), fill=DARK, anchor='lm')
    d.rectangle((1210, 20, 1233, 40), fill='#4386A4')
    d.text((1240, 30), 'Prédit', font=font(20), fill=DARK, anchor='lm')
    im.save(FIG / 'comptage_9.png')
    src = next((ROOT / 'results/mediseg_query/separation').glob('mixed_redbox_light*'))
    Image.open(src).convert('RGB').save(FIG / 'diagnostic.jpg', quality=93)
    with (ROOT / 'results/shape_holdout/confusion.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    labels = ['ronde', 'ovale', 'capsule']
    im = Image.new('RGB', (900, 530), 'white')
    d = ImageDraw.Draw(im)
    d.text((500, 24), 'Forme prédite', font=font(27, True), fill=GREEN, anchor='mm')
    d.text((30, 280), 'Réel', font=font(24, True), fill=GREEN, anchor='mm')
    for j, label in enumerate(labels):
        d.text((200+j*220+105, 68), label, font=font(25, True), fill=DARK, anchor='mm')
        d.text((130, 100+j*137+65), label, font=font(24, True), fill=DARK, anchor='rm')
    for i, row in enumerate(rows):
        for j, label in enumerate(labels):
            val = int(row[label]); x, y = 200+j*220, 100+i*137
            shade_value = int(244-12*val)
            color = (shade_value, min(255,shade_value+15), min(255,shade_value+7))
            d.rectangle((x,y,x+210,y+127), fill=color, outline=LINE, width=2)
            d.text((x+105,y+63), str(val), font=font(38, True), fill=('#FFFFFF' if val >= 12 else DARK), anchor='mm')
    im.save(FIG / 'confusion.png')


def make_current_panels():
    def panels(filename, items, columns, size):
        pw, ph = size
        rows = (len(items)+columns-1)//columns
        im = Image.new('RGB', (columns*pw, rows*ph), 'white')
        d = ImageDraw.Draw(im)
        for i, (source, label) in enumerate(items):
            x, y = (i % columns)*pw, (i // columns)*ph
            d.text((x+pw/2, y+23), label, font=font(25, True), fill=GREEN, anchor='mm')
            src = ImageOps.contain(Image.open(FIG / source).convert('RGB'), (pw-20, ph-55))
            im.paste(src, (x+(pw-src.width)//2, y+45+(ph-55-src.height)//2))
        im.save(FIG / filename)
    panels('resultat_1.png', [('original.png','Image originale'),('annotee.png','Contours classés')], 2, (600,620))
    panels('seuillages.png', [('gris.png','Niveaux de gris'),('saturation.png','Saturation'),
                             ('gradients.png','Gradients'),('masque_multiseuil.png','Masque multiseuil')], 2, (600,410))
    panels('masques.png', [('gradients.png','Gradients'),('masque_multiseuil.png','Multiseuil'),
                          ('masque_separation.png','Séparation')], 3, (500,475))
    panels('comparaison.png', [('original.png','Original'),('gradients.png','Gradients'),
                               ('masque_separation.png','Masque'),('annotee.png','Contours')], 4, (375,365))
    with (FIG / 'mesures.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    im = Image.new('RGB', (1500, 65+len(rows)*60), 'white')
    d = ImageDraw.Draw(im)
    labels = ['ID','Forme','Score','Aire','Périmètre','Circularité','Rapport','Étendue']
    widths = [85,190,150,205,230,220,210,210]
    keys = ['id','label','proba','area','perimeter','circularity','aspect','extent']
    x = 0
    for label, width in zip(labels, widths):
        d.rectangle((x,0,x+width,65), fill=GREEN)
        d.text((x+width/2,32), label, font=font(24, True), fill='white', anchor='mm')
        x += width
    for i, row in enumerate(rows):
        y, x = 65+i*60, 0
        for key, width in zip(keys, widths):
            value = row[key]
            if key == 'proba': value = f'{float(value)*100:.1f} %'
            elif key not in ('id','label'): value = f'{float(value):.4f}'
            d.rectangle((x,y,x+width,y+60), fill=PALE if i%2 == 0 else 'white', outline=LINE)
            d.text((x+width/2,y+30), value, font=font(23), fill=DARK, anchor='mm')
            x += width
    im.save(FIG / 'mesures.png')
    im = Image.new('RGB',(1500,300),'white'); d=ImageDraw.Draw(im)
    for i, (a,b) in enumerate([('Ouvrir','la vérification'),('Modifier','boîtes et classes'),('Valider','les coordonnées'),('Exporter','CSV et image')]):
        x=15+i*375
        d.rounded_rectangle((x,50,x+345,250),15,fill=PALE,outline=GREEN,width=3)
        d.text((x+172,120),a,font=font(30,True),fill=GREEN,anchor='mm')
        d.text((x+172,175),b,font=font(24),fill=DARK,anchor='mm')
    im.save(FIG / 'resultat_2.png')
    im = Image.new('RGB',(1500,260),'white'); d=ImageDraw.Draw(im)
    for i, (a,b) in enumerate([('Image','couleur'),('Gradients','Canny et masque'),('Candidats','contours'),('Séparation','forêt apprise'),('Mesures','géométrie'),('Formes','classe et total')]):
        x=12+i*250
        d.rounded_rectangle((x,54,x+220,198),15,fill=PALE,outline=GREEN,width=3)
        d.text((x+110,105),a,font=font(25,True),fill=GREEN,anchor='mm')
        d.text((x+110,148),b,font=font(22),fill=DARK,anchor='mm')
        if i<5:
            d.line((x+221,126,x+247,126),fill=GREEN,width=4)
            d.polygon([(x+247,126),(x+238,119),(x+238,133)],fill=GREEN)
    im.save(FIG / 'pipeline.png')


def register_fonts():
    for name, file in [('Arial','arial.ttf'), ('Arial-Bold','arialbd.ttf'), ('Arial-Italic','ariali.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(FONT / file)))


def markup(s):
    s = html.escape(s)
    return re.sub(r'https?://[^\s]+', lambda m: '<link href="'+m.group(0)+'" color="'+GREEN+'">'+m.group(0)+'</link>', s)


def pdf_body():
    register_fonts()
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    left, width = 54, w-108
    styles = {
        'p': ParagraphStyle('p', fontName='Arial', fontSize=11.5, leading=17, textColor=colors.HexColor(DARK), alignment=TA_JUSTIFY),
        'h': ParagraphStyle('h', fontName='Arial-Bold', fontSize=13, leading=17, textColor=colors.HexColor(GREEN)),
        'caption': ParagraphStyle('cap', fontName='Arial-Italic', fontSize=9, leading=12, textColor=colors.HexColor(DARK)),
        'cell': ParagraphStyle('cell', fontName='Arial', fontSize=9, leading=12, textColor=colors.HexColor(DARK)),
        'head': ParagraphStyle('head', fontName='Arial-Bold', fontSize=9, leading=12, textColor=colors.white),
    }
    def para(s, style, x, y, span):
        p = Paragraph(markup(s), styles[style])
        _, height = p.wrap(span, 1000)
        p.drawOn(c, x, y-height)
        return y-height
    for page_no, (title, blocks) in enumerate(PAGES, 2):
        c.setFillColor(colors.HexColor(GREEN))
        c.rect(0, h-9, w, 9, fill=1, stroke=0)
        c.setFont('Arial', 9)
        c.drawString(left, h-35, 'Projet de vision par ordinateur')
        c.setStrokeColor(colors.HexColor(LINE))
        c.line(left, h-44, w-left, h-44)
        c.setFont('Arial-Bold', 18)
        c.drawString(left, h-74, title)
        y = h-91
        for b in blocks:
            kind = b[0]
            if kind in ('p','h'):
                if kind == 'h': y -= 3
                y = para(b[1], kind, left, y, width) - (7 if kind == 'p' else 5)
            elif kind == 'fig':
                path = FIG / b[1]
                with Image.open(path) as im: iw, ih = im.size
                scale = min(width/iw, b[3]/ih)
                iw, ih = iw*scale, ih*scale
                c.drawImage(str(path), left+(width-iw)/2, y-ih, iw, ih, mask='auto')
                y -= ih+4
                y = para(b[2], 'caption', left, y, width)-7
            elif kind == 'table':
                headers, rows = b[1:]
                weights = ([2.15]+[1]*(len(headers)-1)) if headers[0] == 'Image' and len(headers) == 7 else [1]*len(headers)
                widths = [width*v/sum(weights) for v in weights]
                for j, row in enumerate([headers]+rows):
                    style = styles['head' if j == 0 else 'cell']
                    ps = [Paragraph(markup(str(v)), style) for v in row]
                    heights = [p.wrap(cw-8, 1000)[1] for p, cw in zip(ps, widths)]
                    rh = max(heights)+9
                    c.setFillColor(colors.HexColor(GREEN if j == 0 else (PALE if j % 2 else '#FFFFFF')))
                    c.rect(left, y-rh, width, rh, fill=1, stroke=0)
                    for k, p in enumerate(ps): p.drawOn(c, left+sum(widths[:k])+4, y-4-heights[k])
                    c.setStrokeColor(colors.HexColor(LINE))
                    c.line(left, y-rh, left+width, y-rh)
                    y -= rh
                y -= 8
            elif kind == 'list':
                for item in b[1]: y = para(item, 'p', left+8, y, width-8)-2
                y -= 4
            elif kind == 'code':
                c.setFillColor(colors.HexColor(PALE))
                c.rect(left, y-24, width, 24, fill=1, stroke=0)
                c.setFillColor(colors.HexColor(DARK))
                c.setFont('Courier', 10)
                c.drawString(left+8, y-16, b[1])
                y -= 32
        if y < 49:
            raise RuntimeError(f'Page {page_no} déborde de {49-y:.1f} points : {title}')
        c.setStrokeColor(colors.HexColor(LINE))
        c.line(left, 39, w-left, 39)
        c.setFillColor(colors.HexColor(GREEN))
        c.setFont('Arial', 9)
        c.drawCentredString(w/2, 24, str(page_no))
        c.showPage()
    c.save()
    return buf.getvalue()


def shade(cell, fill):
    el = OxmlElement('w:shd')
    el.set(qn('w:fill'), fill.lstrip('#'))
    cell._tc.get_or_add_tcPr().append(el)


def add_link(p, url):
    part = p.part
    rid = part.relate_to(url, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink', is_external=True)
    link = OxmlElement('w:hyperlink'); link.set(qn('r:id'), rid)
    run = OxmlElement('w:r'); prop = OxmlElement('w:rPr')
    col = OxmlElement('w:color'); col.set(qn('w:val'), GREEN[1:]); prop.append(col)
    run.append(prop); text = OxmlElement('w:t'); text.text = url; run.append(text); link.append(run); p._p.append(link)


def add_text(p, s):
    match = re.search(r'https?://[^\s]+', s)
    if match:
        p.add_run(s[:match.start()]); add_link(p, match.group()); p.add_run(s[match.end():])
    else: p.add_run(s)


def word_body(cover):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(2.1), Cm(1.9)
    sec.left_margin, sec.right_margin = Cm(2.1), Cm(2.1)
    sec.different_first_page_header_footer = True
    normal = doc.styles['Normal']
    normal.font.name, normal.font.size = 'Arial', Pt(11.5)
    normal.font.color.rgb = RGBColor.from_string(DARK[1:])
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = Pt(17)
    for name, size in [('Heading 1',18), ('Heading 2',13)]:
        st = doc.styles[name]
        st.font.name, st.font.size = 'Arial', Pt(size)
        st.font.bold = True; st.font.color.rgb = RGBColor.from_string(GREEN[1:])
        st.paragraph_format.space_before = Pt(3); st.paragraph_format.space_after = Pt(6)
    header = sec.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.add_run('Projet de vision par ordinateur').font.color.rgb = RGBColor.from_string(GREEN[1:])
    foot = sec.footer.paragraphs[0]; foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE'); foot._p.append(field)
    logo = cover.images[0].data
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(45)
    p.add_run().add_picture(BytesIO(logo), width=Cm(5))
    for s, size in [('ÉCOLE MAROCAINE DES SCIENCES DE L’INGÉNIEUR', 16), ('Filière Intelligence Artificielle et Sciences des Données', 12), ('RAPPORT ACADÉMIQUE', 21), ('Détection, comptage et classification de pilules par vision artificielle', 25), ('Réalisé par', 14), ('Mehdi Moussaid et Badr El Hannak', 17), ('Décembre 2026 · Année universitaire 2026/2027', 12)]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(14)
        r = p.add_run(s); r.bold = True; r.font.size = Pt(size); r.font.color.rgb = RGBColor.from_string(GREEN[1:])
    for title, blocks in PAGES:
        doc.add_page_break()
        doc.add_heading(title, 1)
        for b in blocks:
            kind = b[0]
            if kind == 'h': doc.add_heading(b[1], 2)
            elif kind == 'p':
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; add_text(p, b[1])
            elif kind == 'list':
                for item in b[1]:
                    p = doc.add_paragraph(item); p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = Pt(13)
            elif kind == 'fig':
                path = FIG / b[1]
                with Image.open(path) as im: iw, ih = im.size
                scale = min(475/iw, b[3]/ih)
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(1)
                p.add_run().add_picture(str(path), width=Pt(iw*scale), height=Pt(ih*scale))
                p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(4)
                r = p.add_run(b[2]); r.italic = True; r.font.size = Pt(9)
            elif kind == 'table':
                headers, rows = b[1:]
                table = doc.add_table(rows=0, cols=len(headers)); table.alignment = WD_TABLE_ALIGNMENT.CENTER
                table.autofit = False
                weights = ([2.15]+[1]*(len(headers)-1)) if headers[0] == 'Image' and len(headers) == 7 else [1]*len(headers)
                widths = [475*v/sum(weights) for v in weights]
                for col, width in zip(table.columns, widths): col.width = Pt(width)
                for j, row in enumerate([headers]+rows):
                    cells = table.add_row().cells
                    for cell, value, width in zip(cells, row, widths):
                        cell.width = Pt(width)
                        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                        shade(cell, GREEN if j == 0 else (PALE if j%2 else '#FFFFFF'))
                        p = cell.paragraphs[0]; p.paragraph_format.space_after = Pt(2); p.paragraph_format.line_spacing = Pt(11)
                        r = p.add_run(str(value)); r.font.size = Pt(8.5); r.bold = j == 0
                        if j == 0: r.font.color.rgb = RGBColor(255,255,255)
            elif kind == 'code':
                p = doc.add_paragraph(); r = p.add_run(b[1]); r.font.name = 'Consolas'; r.font.size = Pt(10)
    doc.core_properties.title = 'Détection, comptage et classification des pilules'
    doc.core_properties.author = 'Mehdi Moussaid et Badr El Hannak'
    doc.save(OUT / 'rapport_academique_actualise.docx')


if __name__ == '__main__':
    make_figures()
    make_current_panels()
    old = PdfReader(OUT / 'rapport_academique_pilules_9_photos.pdf')
    cover = old.pages[0]
    pages = PdfReader(BytesIO(pdf_body()))
    writer = PdfWriter(); writer.add_page(cover)
    for page in pages.pages: writer.add_page(page)
    writer.add_metadata({'/Title':'Détection, comptage et classification des pilules', '/Author':'Mehdi Moussaid et Badr El Hannak'})
    with (OUT / 'rapport_academique_actualise.pdf').open('wb') as f: writer.write(f)
    word_body(cover)
    print(f'Rapport généré, {1+len(pages.pages)} pages PDF.')
