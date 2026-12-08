"""Build Deliverable2_Proposed_Methodology.docx (for Google Docs) from the same .md the PDF uses.

The .md holds raw LaTeX (title block, ruled tables, \\cite, thebibliography) that Word and Google Docs
cannot read, so this script rewrites those parts as plain Markdown, runs pandoc with a Trebuchet MS
reference document, and then adds table borders, page margins and upright caption labels.
Run: python3 make_docx.py   (run make_figures.py first; the figures are read from figures/)
"""
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

SRC, OUT = 'Deliverable2_Proposed_Methodology.md', 'Deliverable2_Proposed_Methodology.docx'
MARGIN = 1134  # 2 cm in twips, same as the PDF


def latex_text(t):
    t = re.sub(r'\\emph\{([^}]*)\}', r'*\1*', t)
    t = re.sub(r'\\textbf\{([^}]*)\}', r'**\1**', t)
    return t.replace('``', '\u201c').replace("''", '\u201d').replace('\\&', '&').replace('\\%', '%')


def pipe_table(header, rows, widths):
    # dash counts set the relative column widths; the line must exceed 72 characters for pandoc to use them
    head = '| ' + ' | '.join(f'**{h}**' for h in header) + ' |'
    sep = '|' + '|'.join(':' + '-' * w for w in widths) + '|'
    return '\n'.join([head, sep] + ['| ' + ' | '.join(r) + ' |' for r in rows])


def tabular_rows(block):
    rows = []
    for line in block.splitlines():
        if ' & ' in line and '\\textbf' not in line:
            cells = line.split('\\\\')[0].split(' & ')
            rows.append([latex_text(c.strip()) for c in cells])
    return rows


def convert_latex_block(body, bib):
    if 'Before the Build Breaks' in body:
        return ('::: {custom-style="Title"}\nBefore the Build Breaks: Predicting the First Failure in GitHub Actions\n:::\n\n'
                '::: {custom-style="Subtitle"}\nCOMP-5011 Machine Learning & Neural Networks\\\nDamola Olutoke | 1348610\n:::')
    if 'Research questions' in body:
        items = re.findall(r'\\item (.*)', body)
        return '**Research questions:**\n\n' + '\n'.join(f'{i + 1}. {q}' for i, q in enumerate(items))
    if 'Approach and finding' in body:
        return pipe_table(['Paper', 'Approach and finding', 'What this project takes'], tabular_rows(body), [22, 52, 26])
    if 'The counts below' in body:
        header = ['Usable runs', 'Period', 'Repositories', 'Workflows', 'Pass/fail runs', 'Failed runs', 'Onsets']
        return 'The counts below were computed from that file for this proposal.\n\n' + pipe_table(header, tabular_rows(body), [13, 17, 14, 13, 14, 14, 14])
    if '\\pagebreak' in body or '\\newpage' in body:
        return '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'
    if 'thebibliography' in body:
        return '# References\n\n' + '\n\n'.join(f'[{i + 1}] {latex_text(t)}' for i, (_, t) in enumerate(bib))
    return ''  # spacing commands only


def build_markdown():
    s = open(SRC, encoding='utf-8').read()
    s = re.sub(r'\A---\n.*?\n---\n', '', s, flags=re.S)
    bib = [(k, ' '.join(t.split())) for k, t in
           re.findall(r'\\bibitem\{(\w+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})', s, flags=re.S)]
    number = {k: i + 1 for i, (k, _) in enumerate(bib)}
    s = re.sub(r'```\{=latex\}\n(.*?)\n```', lambda m: convert_latex_block(m.group(1), bib), s, flags=re.S)
    s = re.sub(r'\\cite\{([^}]*)\}', lambda m: '[' + ', '.join(str(number[k.strip()]) for k in m.group(1).split(',')) + ']', s)
    s = re.sub(r'\\textsuperscript\{([^}]*)\}', r'^\1^', s)  # pandoc superscript syntax
    count = iter(range(1, 100))
    s = re.sub(r'!\[(.*?)\]\(', lambda m: f'![**Figure {next(count)}:** {m.group(1)}](', s)
    assert '\\' not in re.sub(r'\\\n', '', s.replace('```{=openxml}', '')), 'unconverted LaTeX left'
    return s


def reference_doc(path):
    """pandoc's default reference.docx, restyled: Trebuchet MS, 10 pt body, black headings, compact spacing."""
    raw = subprocess.run(['pandoc', '--print-default-data-file', 'reference.docx'], capture_output=True, check=True).stdout
    tmp = path + '.src'
    open(tmp, 'wb').write(raw)
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == 'word/theme/theme1.xml':
                data = re.sub(rb'<a:latin typeface="[^"]*"', b'<a:latin typeface="Trebuchet MS"', data)
            if item.filename == 'word/styles.xml':
                x = data.decode()
                x = re.sub(r'<w:color w:val="0F4761"[^>]*/>', '', x)
                x = re.sub(r'(<w:rPrDefault>\s*<w:rPr>\s*)<w:rFonts[^>]*/>(\s*)<w:sz w:val="24" />(\s*)<w:szCs w:val="24" />',
                           r'\1<w:rFonts w:ascii="Trebuchet MS" w:hAnsi="Trebuchet MS" w:eastAsia="Trebuchet MS" w:cs="Trebuchet MS" />'
                           r'\2<w:sz w:val="20" />\3<w:szCs w:val="20" />', x, count=1)
                assert 'w:ascii="Trebuchet MS"' in x, 'default font not set'
                # headings and title name the theme font; set Trebuchet MS explicitly there too
                x = re.sub(r'<w:rFonts w:asciiTheme="majorHAnsi"[^>]*/>', '<w:rFonts w:ascii="Trebuchet MS" w:hAnsi="Trebuchet MS" />', x)

                def style(sid, f):
                    nonlocal x
                    x = re.sub(r'(<w:style [^>]*w:styleId="%s".*?</w:style>)' % sid, lambda m: f(m.group(1)), x, count=1, flags=re.S)
                style('Normal', lambda t: t.replace('<w:qFormat />', '<w:qFormat />\n    <w:rPr><w:rFonts w:ascii="Trebuchet MS" w:hAnsi="Trebuchet MS" w:cs="Trebuchet MS" /><w:sz w:val="20" /><w:szCs w:val="20" /></w:rPr>', 1))
                style('Title', lambda t: t.replace('<w:jc w:val="center" />', '<w:jc w:val="left" />')
                      .replace('w:val="56"', 'w:val="32"').replace('w:after="80"', 'w:after="120"'))
                style('Subtitle', lambda t: re.sub(r'<w:numPr>.*?</w:numPr>', '', t, flags=re.S)
                      .replace('<w:spacing w:val="15" />', '').replace('w:val="28"', 'w:val="22"'))
                style('Heading1', lambda t: t.replace('w:val="40"', 'w:val="24"').replace('<w:sz ', '<w:b /><w:sz ', 1)
                      .replace('w:before="360" w:after="80"', 'w:before="200" w:after="60"'))
                style('Heading2', lambda t: t.replace('w:val="32"', 'w:val="20"').replace('<w:sz ', '<w:b /><w:sz ', 1)
                      .replace('w:before="160" w:after="80"', 'w:before="120" w:after="40"'))
                style('BodyText', lambda t: t.replace('w:before="180" w:after="180"', 'w:before="0" w:after="100"'))
                style('Caption', lambda t: t.replace('<w:i />', '<w:i /><w:sz w:val="18" /><w:szCs w:val="18" />'))
                data = x.encode()
            zout.writestr(item, data)
    os.remove(tmp)


BORDERS = ('<w:tblBorders>' + ''.join(f'<w:{e} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
           for e in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV')) + '</w:tblBorders>'
           '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="90" w:type="dxa"/>'
           '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tblCellMar>')


def postprocess(path):
    tmp = path + '.tmp'
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == 'word/document.xml':
                x = data.decode()
                x = x.replace('<w:tblPr>', '<w:tblPr>' + BORDERS)
                pg = f'<w:pgMar w:top="{MARGIN}" w:right="{MARGIN}" w:bottom="{MARGIN}" w:left="{MARGIN}" w:header="720" w:footer="720" w:gutter="0"/>'
                pg = '<w:pgSz w:w="12240" w:h="15840"/>' + pg  # US Letter, like the PDF
                x = re.sub(r'<w:pgMar[^>]*/>', pg, x) if '<w:pgMar' in x else x.replace('</w:sectPr>', pg + '</w:sectPr>')
                # pandoc sizes table grids for 1-inch margins; stretch each grid to the 2 cm text width
                text_w = 12240 - 2 * MARGIN

                def stretch(m):
                    cols = [int(c) for c in re.findall(r'<w:gridCol w:w="(\d+)"', m.group(0))]
                    new = [round(c * text_w / sum(cols)) for c in cols]
                    return '<w:tblGrid>' + ''.join(f'<w:gridCol w:w="{c}" />' for c in new) + '</w:tblGrid>'
                x = re.sub(r'<w:tblGrid>.*?</w:tblGrid>', stretch, x, flags=re.S)
                # caption labels: bold and upright, caption text stays italic
                x = re.sub(r'(<w:pStyle w:val="ImageCaption"\s*/>.*?</w:p>)',
                           lambda m: m.group(1).replace('<w:b />', '<w:b /><w:i w:val="0" />', 1), x, flags=re.S)
                data = x.encode()
            zout.writestr(item, data)
    shutil.move(tmp, path)


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as d:
        md, ref = os.path.join(d, 'doc.md'), os.path.join(d, 'ref.docx')
        open(md, 'w', encoding='utf-8').write(build_markdown())
        reference_doc(ref)
        subprocess.run(['pandoc', md, '-o', OUT, '--reference-doc', ref, '--resource-path', '.'], check=True)
    postprocess(OUT)
    print('Built', os.path.abspath(OUT))
