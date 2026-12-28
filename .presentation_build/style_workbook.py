"""Set the exported chart workbook's default font to the deck typeface."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

source = Path('.presentation_build/candidate.pptx')
target = Path('.presentation_build/styled.pptx')
with ZipFile(source) as src, ZipFile(target, 'w') as dst:
    for entry in src.infolist():
        data = src.read(entry.filename)
        if entry.filename.endswith('.xlsx'):
            result = BytesIO()
            with ZipFile(BytesIO(data)) as book, ZipFile(result, 'w') as out:
                for part in book.infolist():
                    content = book.read(part.filename)
                    if part.filename == 'xl/styles.xml':
                        content = content.replace(b'<x:font />', b'<x:font><x:name val="Arial"/><x:sz val="11"/></x:font>')
                    out.writestr(part, content)
            data = result.getvalue()
        dst.writestr(entry, data)
