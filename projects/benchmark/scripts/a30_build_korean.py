"""Korean reference translation of the release manuscript (Preprints variant), for internal review.

The English Preprints build of release REV is the single source for everything that is not prose: preamble, tables,
figures (with their English captions), equations inside floats, the bibliography and the appendix tables are copied
from it unchanged. Only the prose comes from the hand translation in papers/<REV>/korean/src/ko_body_*.tex, where each
table/figure position is marked [[FLOATn]] in the order of the English body.

Checks before compiling (the build stops on any failure):
  * every [[FLOATn]] marker appears exactly once and matches the number of floats in the English body;
  * the \\label, \\ref and \\cite keys of the prose are the same sets as in the English prose;
  * numbers: every number in the English prose also appears in the Korean prose (a report lists the differences, which
    are expected only where English words such as "nine" or "1.2 million" are written differently in Korean).

Korean text is typeset with LuaLaTeX without luaotfload/luatexko (not installed here): kofont.lua loads a Korean
TrueType font with LuaTeX's built-in fontloader and moves Hangul glyphs onto it. The font is read from the Windows font
folder at build time and embedded as a subset in the PDF; it is not copied into the repository.
  python a30_build_korean.py
"""
from __future__ import annotations

import collections
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from a29_build_manuscript import STEM, TITLE
from a29_common import EVIDENCE_TAG, FREEZE_DATE, PAPER_OUT, REV, ROOT

HERE = Path(__file__).resolve().parent
KO = PAPER_OUT / 'korean'
SRC = KO / 'src'
BUILD = KO / 'build'
FONTS = {'HANBatang.ttf': Path('/mnt/c/Windows/Fonts/HANBatang.ttf'), 'HANBatangB.ttf': Path('/mnt/c/Windows/Fonts/HANBatangB.ttf')}
KO_TITLE = ('비지도 DLG-GNN을 이용한 그래프 이상 탐지: 정확한 메모리 절약 학습, 구성요소 분석, 교차 도메인 평가' if REV >= 'a31' else
            '사기 및 사이버보안을 위한 그래프 이상 탐지: 탐지 품질과 GPU 메모리 실행 가능성에 대한 교차 도메인 벤치마크')
FLOAT_RE = re.compile(r'\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}', re.S)


def split_english():
    stem = STEM.format('Preprints')
    tex = (PAPER_OUT / 'preprints' / f'{stem}.tex').read_text()
    i = tex.index('\\begin{document}')
    pre, body = tex[:i], tex[i:]
    floats = [m.group(0) for m in FLOAT_RE.finditer(body)]
    prose = FLOAT_RE.sub('', body)
    return stem, pre, prose, floats


def keys(text, cmd):
    out = set()
    for m in re.finditer(r'\\' + cmd + r'\{([^}]*)\}', text):
        out.update(k.strip() for k in m.group(1).split(','))
    return out


def numbers(text):
    text = re.sub(r'\\(label|ref|cite|nolinkurl|url|texttt)\{[^}]*\}', ' ', text)
    return collections.Counter(re.findall(r'\d+(?:[.,]\d+)*', text))


def korean_preamble(pre):
    pre = pre.replace('\\usepackage[utf8]{inputenc}\n', '')
    pre = pre.replace('\\documentclass[11pt, a4paper]{article}\n',
                      '\\documentclass[11pt, a4paper]{article}\n'
                      '% Korean reference translation: CM fonts as in the pdfLaTeX build, Hangul via kofont.lua (LuaLaTeX)\n'
                      '\\renewcommand\\encodingdefault{OT1}\\renewcommand\\rmdefault{cmr}\\renewcommand\\sfdefault{cmss}'
                      '\\renewcommand\\ttdefault{cmtt}\n', 1)
    assert '\\renewcommand\\encodingdefault{OT1}' in pre
    title = '\\title{' + TITLE + '}'
    assert title in pre
    pre = pre.replace(title, '\\title{' + KO_TITLE + '\\\\[4pt]{\\large\\normalfont (영문 원제: ' + TITLE + ')}}')
    state = '동결' if REV < 'a31' else '검토본'
    pre = pre.replace('\\date{\\today}', '\\date{한국어 참고 번역본 --- 영문판 ' + REV.upper() + ' (' + FREEZE_DATE + ' ' + state + ') 기준}')
    pre += ('\\directlua{require("kofont")}\n'
            '\\AtBeginDocument{\\fontencoding{OT1}\\selectfont}\n'
            '\\linespread{1.15}\\setlength{\\emergencystretch}{3em}\\sloppy\n'
            '\\renewcommand{\\abstractname}{초록}\\renewcommand{\\refname}{참고문헌}\n'
            '\\renewcommand{\\authorcontributions}[1]{\\par\\medskip\\noindent\\textbf{저자 기여: }#1}\n'
            '\\renewcommand{\\funding}[1]{\\par\\smallskip\\noindent\\textbf{연구비: }#1}\n'
            '\\renewcommand{\\institutionalreview}[1]{\\par\\smallskip\\noindent\\textbf{기관 심의: }#1}\n'
            '\\renewcommand{\\informedconsent}[1]{\\par\\smallskip\\noindent\\textbf{연구 참여 동의: }#1}\n'
            '\\renewcommand{\\dataavailability}[1]{\\par\\smallskip\\noindent\\textbf{데이터 가용성: }#1}\n'
            '\\renewcommand{\\conflictsofinterest}[1]{\\par\\smallskip\\noindent\\textbf{이해 상충: }#1}\n')
    return pre


def main():
    stem, pre, en_prose, floats = split_english()
    ko = ''.join((SRC / f'ko_body_{i}.tex').read_text() for i in (1, 2, 3, 4))
    ko = ko.replace('@@EVIDENCE_TAG@@', EVIDENCE_TAG)  # release tag filled at build time (A31)
    assert '@@' not in ko
    marks = re.findall(r'\[\[FLOAT(\d+)\]\]', ko)
    assert [int(m) for m in marks] == list(range(1, len(floats) + 1)), (len(marks), len(floats))
    ko_prose = re.sub(r'\[\[FLOAT\d+\]\]', '', ko)
    for cmd in ('label', 'ref', 'cite'):
        a, b = keys(en_prose, cmd), keys(ko_prose, cmd)
        assert a == b, (cmd, 'missing in Korean:', sorted(a - b), 'extra:', sorted(b - a))
    ne, nk = numbers(en_prose), numbers(ko_prose)
    missing = {k: v - nk.get(k, 0) for k, v in ne.items() if v > nk.get(k, 0)}
    extra = {k: v - ne.get(k, 0) for k, v in nk.items() if v > ne.get(k, 0)}
    print('numbers in English prose not matched in Korean:', missing or 'none')
    print('numbers only in Korean prose:', extra or 'none')
    body = re.sub(r'\[\[FLOAT(\d+)\]\]', lambda m: floats[int(m.group(1)) - 1], ko)
    tex = korean_preamble(pre) + body

    if BUILD.exists():
        shutil.rmtree(BUILD)
    with zipfile.ZipFile(PAPER_OUT / 'preprints' / 'source_bundle.zip') as z:
        z.extractall(BUILD)
    name = f'{stem.replace("Preprints", "Korean")}'
    (BUILD / f'{stem}.tex').unlink()
    (BUILD / f'{name}.tex').write_text(tex)
    shutil.copyfile(HERE / 'kofont.lua', BUILD / 'kofont.lua')
    for f, p in FONTS.items():
        shutil.copyfile(p, BUILD / f)
    log = (KO / 'build.log').open('wb')
    subprocess.run(['latexmk', '-lualatex', '-interaction=nonstopmode', '-halt-on-error', f'{name}.tex'], cwd=BUILD,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
    shutil.copyfile(BUILD / f'{name}.pdf', KO / f'{name}.pdf')
    for f in FONTS:  # the font is only embedded (subset) in the PDF; do not keep copies of the font files
        (BUILD / f).unlink()
    text = (BUILD / f'{name}.log').read_text(errors='replace')
    warn = [r for r in text.splitlines() if any(k in r for k in ('Overfull', 'undefined', 'Missing character', 'multiply defined'))]
    pages = re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', str(KO / f'{name}.pdf')], capture_output=True, text=True).stdout).group(1)
    print(f'{KO / (name + ".pdf")}: {pages} pages; warnings: {len(warn)}')
    for w in warn[:20]:
        print('  ', w)
    return 0


if __name__ == '__main__':
    sys.exit(main())
