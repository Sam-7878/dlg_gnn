"""Korean reading edition of the R325 article (Preprints layout), for internal review.

Only the prose is translated. Figures, tables (including the inline key-terms table), equations,
\\input{data/...} tables, the bibliography and the abbreviation list are reused unchanged from the
English source in papers/submission_325/common.

Translated sources (papers/submission_325/korean/):
  manuscript_body_ko.tex, declarations_ko.tex, abstract_ko.txt

Checks before compiling (the build stops on failure):
  * the sequence of figure/table environments, \\input{data/...} lines and equation environments is
    identical to the English body (byte for byte);
  * the \\label, \\ref, \\cite and \\STab keys are the same sets as in the English body;
  * every number in the English prose appears in the Korean prose (differences are listed; they are
    expected only where English words such as "five" are written as digits in Korean).

Hangul is typeset with LuaLaTeX via kofont.lua (HAN Batang from the Windows font folder, embedded as a
subset; the font files are not kept). Run after build.py so supplement_refs.tex is current.
  python scripts/revision325/build_korean.py
Output: papers/submission_325/korean/tds_325_korean.pdf
"""
import collections
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PAPER = PROJECT / 'papers/submission_325'
COMMON, KO = PAPER / 'common', PAPER / 'korean'
STAGE = PAPER / 'build/korean'
FONTS = {'HANBatang.ttf': Path('/mnt/c/Windows/Fonts/HANBatang.ttf'),
         'HANBatangB.ttf': Path('/mnt/c/Windows/Fonts/HANBatangB.ttf')}
NAME = 'tds_325_korean'
KO_TITLE = '관측 시점과 그래프 크기: 블록체인 이상 탐지에서 그래프 신경망을 평가하기 위한 단순한 두 가지 요건'
FIXED = re.compile(r'\\begin\{(figure|table|equation)\}.*?\\end\{\1\}|\\input\{data/[^}]+\}', re.S)
ENV = {'SOURCE_DATE_EPOCH': '1796515200', 'FORCE_SOURCE_DATE': '1'}


def keys(text, cmd):
    out = set()
    for m in re.finditer(r'\\' + cmd + r'\{([^}]*)\}', text):
        out.update(k.strip() for k in m.group(1).split(','))
    return out


def numbers(text):
    text = re.sub(r'\\(label|ref|cite|STab|path|url|texttt|input)\{[^}]*\}', ' ', text)
    return collections.Counter(re.findall(r'\d+(?:[.,]\d+)*', text))


def expand_source(en):
    """Fill [[Fn]] markers of manuscript_body_ko.src.tex with the n-th fixed block of the English body."""
    src = KO / 'manuscript_body_ko.src.tex'
    if not src.exists():
        return
    blocks = [m.group(0) for m in FIXED.finditer(en)]
    text = src.read_text()
    marks = [int(m) for m in re.findall(r'\[\[F(\d+)\]\]', text)]
    assert marks == list(range(1, len(blocks) + 1)), (marks, len(blocks))
    text = re.sub(r'\[\[F(\d+)\]\]', lambda m: blocks[int(m.group(1)) - 1], text)
    (KO / 'manuscript_body_ko.tex').write_text(text)


def main():
    en = (COMMON / 'manuscript_body.tex').read_text()
    expand_source(en)
    ko = (KO / 'manuscript_body_ko.tex').read_text()
    fe, fk = FIXED.findall(en), FIXED.findall(ko)
    fe, fk = [m.group(0) for m in FIXED.finditer(en)], [m.group(0) for m in FIXED.finditer(ko)]
    assert fe == fk, f'fixed blocks differ: {len(fe)} English vs {len(fk)} Korean; first mismatch at ' + \
        str(next((i for i, (a, b) in enumerate(zip(fe, fk)) if a != b), min(len(fe), len(fk))))
    for cmd in ('label', 'ref', 'cite', 'STab'):
        a, b = keys(en, cmd), keys(ko, cmd)
        assert a == b, (cmd, 'missing in Korean:', sorted(a - b), 'extra:', sorted(b - a))
    pe, pk = FIXED.sub(' ', en), FIXED.sub(' ', ko)
    ne, nk = numbers(pe), numbers(pk)
    missing = {k: v - nk.get(k, 0) for k, v in ne.items() if v > nk.get(k, 0)}
    extra = {k: v - ne.get(k, 0) for k, v in nk.items() if v > ne.get(k, 0)}
    abs_en, abs_ko = (COMMON / 'abstract.txt').read_text(), (KO / 'abstract_ko.txt').read_text()
    amiss = {k: v for k, v in numbers(abs_en).items() if v > numbers(abs_ko).get(k, 0)}
    print(f'fixed blocks identical: {len(fe)}')
    print('numbers in English prose not matched in Korean:', missing or 'none')
    print('numbers only in Korean prose:', extra or 'none')
    print('abstract numbers missing in Korean:', amiss or 'none')
    assert not amiss

    if STAGE.exists():
        shutil.rmtree(STAGE)
    shutil.copytree(COMMON, STAGE, ignore=shutil.ignore_patterns('*.py', '*.svg', '*.txt'))
    for f in ('manuscript_body_ko.tex', 'declarations_ko.tex'):
        shutil.copyfile(KO / f, STAGE / f)
    shutil.copyfile(HERE / 'kofont.lua', STAGE / 'kofont.lua')
    for f, p in FONTS.items():
        shutil.copyfile(p, STAGE / f)

    tex = (PAPER / 'venues/preprints/preprint_main.tex').read_text()
    title = re.search(r'\\title\{(.*)\}', tex).group(1)
    edits = [
        ('\\input{glyphtounicode}\n\\pdfgentounicode=1\n', ''),
        ('\\usepackage[utf8]{inputenc}\n', ''),
        ('\\documentclass[11pt,a4paper]{article}\n',
         '\\documentclass[11pt,a4paper]{article}\n'
         '% Korean reading edition: CM fonts as in the English build, Hangul via kofont.lua (LuaLaTeX)\n'
         '\\renewcommand\\encodingdefault{OT1}\\renewcommand\\rmdefault{cmr}\\renewcommand\\sfdefault{cmss}'
         '\\renewcommand\\ttdefault{cmtt}\n'),
        ('\\title{' + title + '}', '\\title{' + KO_TITLE + '\\\\[4pt]{\\large\\normalfont (영문 원제: ' + title + ')}}'),
        ('\\date{}', '\\date{한국어 참고 번역본 --- 영문판 R325 (2026-12-06) 기준. 그림·표·참고문헌은 영문 그대로 둔다.}'),
        ('\\input{manuscript_body}', '\\input{manuscript_body_ko}'),
        ('\\input{supplement_refs}\n', '\\input{supplement_refs}\n'
         '\\renewcommand{\\TDSReplayReference}{수치 재현 패키지에는 보류 데이터의 점수 배열, 분할 정의, 실행 해시, '
         '감사용 명령줄 도구가 들어 있다. 이 패키지는 \\TDSDataDOI{}에 보관되어 있으며, 코드는 \\TDSRepository{}에서도 받을 수 있다.}\n'
         '\\renewcommand{\\STab}[1]{\\ifcsname tdsS@#1\\endcsname 표~\\csname tdsS@#1\\endcsname'
         '\\else\\textbf{표~S??}\\PackageWarning{tds}{Undefined supplement reference #1}\\fi}\n'
         '\\directlua{require("kofont")}\n'
         '\\AtBeginDocument{\\fontencoding{OT1}\\selectfont}\n'
         '\\linespread{1.15}\\sloppy\n'
         '\\renewcommand{\\abstractname}{초록}\\renewcommand{\\refname}{참고문헌}\n'
         '\\renewcommand{\\figurename}{그림}\\renewcommand{\\tablename}{표}\n'
         '\\renewcommand{\\supplementary}[1]{\\par\\medskip\\noindent\\textbf{보충 자료: }#1\\par}\n'
         '\\renewcommand{\\authorcontributions}[1]{\\par\\medskip\\noindent\\textbf{저자 기여: }#1\\par}\n'
         '\\renewcommand{\\funding}[1]{\\par\\medskip\\noindent\\textbf{연구비 지원: }#1\\par}\n'
         '\\renewcommand{\\institutionalreview}[1]{\\par\\medskip\\noindent\\textbf{기관 심의: }#1\\par}\n'
         '\\renewcommand{\\informedconsent}[1]{\\par\\medskip\\noindent\\textbf{연구 참여 동의: }#1\\par}\n'
         '\\renewcommand{\\dataavailability}[1]{\\par\\medskip\\noindent\\textbf{데이터 가용성 진술: }#1\\par}\n'
         '\\renewcommand{\\acknowledgments}[1]{\\par\\medskip\\noindent\\textbf{감사의 글 / 생성형 AI 사용: }#1\\par}\n'
         '\\renewcommand{\\conflictsofinterest}[1]{\\par\\medskip\\noindent\\textbf{이해 상충: }#1\\par}\n'),
    ]
    for a, b in edits:
        assert a in tex, a
        tex = tex.replace(a, b)
    tex = re.sub(r'\\begin\{abstract\}\n.*?\n\\end\{abstract\}',
                 lambda m: '\\begin{abstract}\n' + abs_ko.strip() + '\n\\end{abstract}', tex, flags=re.S)
    tex = re.sub(r'\\noindent\\textbf\{Keywords: \}.*', lambda m: '\\noindent\\textbf{주제어: }이상 탐지; 그래프 신경망; '
                 '블록체인 사기 탐지; 관측 창; 그래프 크기; 평가 절차; 재현성', tex)
    assert abs_ko.strip() in tex
    (STAGE / f'{NAME}.tex').write_text(tex)

    import os
    log = (KO / 'build.log').open('wb')
    try:
        subprocess.run(['latexmk', '-lualatex', '-interaction=nonstopmode', '-halt-on-error', f'{NAME}.tex'],
                       cwd=STAGE, stdout=log, stderr=subprocess.STDOUT, check=True, env={**os.environ, **ENV})
    finally:
        for f in FONTS:  # the font is only embedded (subset) in the PDF; do not keep copies
            (STAGE / f).unlink(missing_ok=True)
    shutil.copyfile(STAGE / f'{NAME}.pdf', KO / f'{NAME}.pdf')
    text = (STAGE / f'{NAME}.log').read_text(errors='replace')
    warn = [r for r in text.splitlines() if any(k in r for k in ('Overfull', 'undefined', 'Missing character',
                                                                  'multiply defined', 'Undefined supplement'))]
    pages = re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', str(KO / f'{NAME}.pdf')], capture_output=True,
                                                        text=True).stdout).group(1)
    print(f'{KO / (NAME + ".pdf")}: {pages} pages; warnings: {len(warn)}')
    for w in warn[:20]:
        print('  ', w)
    return 1 if any('undefined' in w or 'Missing character' in w or 'Undefined supplement' in w for w in warn) else 0


if __name__ == '__main__':
    sys.exit(main())
