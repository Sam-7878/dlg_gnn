#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Presentation PPTX for TDS R325 Paper.
Title: Observation Time and Graph Size: Two Simple Requirements for Evaluating
       Graph Neural Networks in Blockchain Anomaly Detection
Target: 19 slides (16:9 widescreen), accessible explanations + rich speaker notes
        with beginner-friendly terminology glossaries.
Constraints:
- Zero mentions of forbidden audience labels.
- Zero raw Markdown ('**') or LaTeX ('$','\\rightarrow','\\text{','\\log').
- Aspect-ratio-safe fitted figures within slide bounds (top+height <= 7.05").
"""

import os
import re
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor

# Color Palette (Slate / Navy / Teal / Purple / Coral / Amber)
BG_COLOR = RGBColor(248, 250, 252)       # Slate 50
TEXT_DARK = RGBColor(15, 23, 42)         # Slate 900
TEXT_MUTED = RGBColor(71, 85, 105)       # Slate 600
TEXT_LIGHT = RGBColor(148, 163, 184)     # Slate 400

PRIMARY = RGBColor(30, 58, 138)          # Deep Navy
PRIMARY_ACCENT = RGBColor(37, 99, 235)   # Blue 600
PRIMARY_LIGHT = RGBColor(239, 246, 255)  # Blue 50

TEAL = RGBColor(13, 148, 136)            # Teal 600
TEAL_LIGHT = RGBColor(240, 253, 250)     # Teal 50

CORAL = RGBColor(225, 29, 72)            # Rose 600
CORAL_LIGHT = RGBColor(255, 241, 242)    # Rose 50

AMBER = RGBColor(217, 119, 6)            # Amber 600
AMBER_LIGHT = RGBColor(254, 243, 199)    # Amber 50

PURPLE = RGBColor(126, 34, 206)          # Purple 700
PURPLE_LIGHT = RGBColor(250, 245, 255)   # Purple 50

CARD_BG = RGBColor(255, 255, 255)        # White
CARD_BORDER = RGBColor(226, 232, 240)    # Slate 200

FONT_NAME = "Malgun Gothic"
TOTAL_SLIDES = 19

FIGURES_DIR = "/mnt/d/_Work/goat_bank/dlg_gnn/projects/tds/papers/submission_325/slides_figures"
OUTPUT_PPTX = "/mnt/d/_Work/goat_bank/dlg_gnn/projects/tds/papers/submission_325/korean/TDS_R325_Presentation.pptx"


def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def apply_background(slide):
    bg_shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5)
    )
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = BG_COLOR
    bg_shape.line.fill.background()
    return bg_shape


def add_rich_runs(paragraph, text, font_size, base_color=TEXT_DARK, bold_color=None, default_bold=False):
    """Parse **bold** spans cleanly into native pptx runs with zero literal '**'."""
    if bold_color is None:
        bold_color = base_color
    tokens = re.split(r"(\*\*.*?\*\*)", text)
    for tok in tokens:
        if not tok:
            continue
        run = paragraph.add_run()
        run.font.name = FONT_NAME
        run.font.size = font_size
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            run.text = tok[2:-2]
            run.font.bold = True
            run.font.color.rgb = bold_color
        else:
            run.text = tok
            run.font.bold = default_bold
            run.font.color.rgb = base_color


def add_header(slide, category, title, subtitle=None, pill_color=PRIMARY_ACCENT, pill_bg=PRIMARY_LIGHT):
    pill = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.42), Inches(2.4), Inches(0.34)
    )
    pill.fill.solid()
    pill.fill.fore_color.rgb = pill_bg
    pill.line.color.rgb = pill_color
    pill.line.width = Pt(1)
    tf_p = pill.text_frame
    tf_p.word_wrap = True
    tf_p.margin_left = Inches(0.08)
    tf_p.margin_right = Inches(0.08)
    tf_p.margin_top = Inches(0.03)
    tf_p.margin_bottom = Inches(0.03)
    p = tf_p.paragraphs[0]
    p.text = category
    p.font.name = FONT_NAME
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = pill_color
    p.alignment = PP_ALIGN.CENTER

    txBox = slide.shapes.add_textbox(Inches(0.8), Inches(0.84), Inches(11.733), Inches(1.08))
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0

    p_title = tf.paragraphs[0]
    add_rich_runs(p_title, title, Pt(21), TEXT_DARK, PRIMARY, default_bold=True)

    if subtitle:
        p_sub = tf.add_paragraph()
        p_sub.space_before = Pt(3)
        add_rich_runs(p_sub, subtitle, Pt(12.5), TEXT_MUTED, TEXT_DARK, default_bold=False)


def add_footer(slide, slide_num):
    tb_l = slide.shapes.add_textbox(Inches(0.8), Inches(7.05), Inches(8.0), Inches(0.32))
    tf_l = tb_l.text_frame
    tf_l.margin_left = 0
    tf_l.margin_top = 0
    p_l = tf_l.paragraphs[0]
    p_l.text = "TDS R325 | 관측 시점과 그래프 크기"
    p_l.font.name = FONT_NAME
    p_l.font.size = Pt(10)
    p_l.font.color.rgb = TEXT_LIGHT

    tb_r = slide.shapes.add_textbox(Inches(10.5), Inches(7.05), Inches(2.033), Inches(0.32))
    tf_r = tb_r.text_frame
    tf_r.margin_right = 0
    tf_r.margin_top = 0
    p_r = tf_r.paragraphs[0]
    p_r.text = f"{slide_num} / {TOTAL_SLIDES}"
    p_r.font.name = FONT_NAME
    p_r.font.size = Pt(10)
    p_r.font.bold = True
    p_r.font.color.rgb = TEXT_MUTED
    p_r.alignment = PP_ALIGN.RIGHT


def add_card(slide, left, top, width, height, title=None, title_color=PRIMARY, bg_color=CARD_BG, border_color=CARD_BORDER):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1)

    if title:
        tb = slide.shapes.add_textbox(left + Inches(0.22), top + Inches(0.14), width - Inches(0.44), Inches(0.44))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_right = 0
        tf.margin_top = 0
        tf.margin_bottom = 0
        p = tf.paragraphs[0]
        add_rich_runs(p, title, Pt(14.5), title_color, title_color, default_bold=True)
    return card


def add_bullets_to_card(slide, left, top, width, height, items, font_size=Pt(12), space_after=Pt(6.5), bold_color=PRIMARY):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)

    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = space_after
        p.line_spacing = 1.15

        if ": " in item and not item.lstrip().startswith("**"):
            prefix, rest = item.split(": ", 1)
            # Only treat as label prefix if prefix is concise and doesn't contain newlines
            if "\n" not in prefix and len(prefix) <= 45:
                r1 = p.add_run()
                r1.text = "• " + prefix + ": "
                r1.font.name = FONT_NAME
                r1.font.bold = True
                r1.font.size = font_size
                r1.font.color.rgb = TEXT_DARK
                add_rich_runs(p, rest, font_size, TEXT_DARK, bold_color)
                continue

        r_dot = p.add_run()
        r_dot.text = "• "
        r_dot.font.name = FONT_NAME
        r_dot.font.size = font_size
        r_dot.font.bold = True
        r_dot.font.color.rgb = bold_color
        add_rich_runs(p, item, font_size, TEXT_DARK, bold_color)


def add_stat_card(slide, left, top, width, height, value, label, sublabel=None, accent_color=PRIMARY_ACCENT, bg_color=CARD_BG):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    tb = slide.shapes.add_textbox(left + Inches(0.12), top + Inches(0.12), width - Inches(0.24), height - Inches(0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0

    p_val = tf.paragraphs[0]
    p_val.text = value
    p_val.font.name = FONT_NAME
    p_val.font.size = Pt(22)
    p_val.font.bold = True
    p_val.font.color.rgb = accent_color
    p_val.alignment = PP_ALIGN.CENTER

    p_lbl = tf.add_paragraph()
    p_lbl.text = label
    p_lbl.font.name = FONT_NAME
    p_lbl.font.size = Pt(11.5)
    p_lbl.font.bold = True
    p_lbl.font.color.rgb = TEXT_DARK
    p_lbl.alignment = PP_ALIGN.CENTER
    p_lbl.space_before = Pt(3)

    if sublabel:
        p_sub = tf.add_paragraph()
        p_sub.text = sublabel
        p_sub.font.name = FONT_NAME
        p_sub.font.size = Pt(10)
        p_sub.font.color.rgb = TEXT_MUTED
        p_sub.alignment = PP_ALIGN.CENTER
        p_sub.space_before = Pt(2)


def add_fitted_picture(slide, filename, box_left, box_top, box_width, box_height, caption=None, with_card=True):
    """Place PNG scaled proportionally inside box, never exceeding y = 6.95\"."""
    img_path = os.path.join(FIGURES_DIR, filename)
    max_bottom = Inches(6.95)
    if box_top + box_height > max_bottom:
        box_height = max_bottom - box_top

    if with_card:
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, box_left, box_top, box_width, box_height)
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG
        card.line.color.rgb = CARD_BORDER
        card.line.width = Pt(1)

    pad_x = Inches(0.12)
    pad_top = Inches(0.10)
    cap_h = Inches(0.42) if caption else Inches(0.10)

    avail_w = box_width - 2 * pad_x
    avail_h = box_height - pad_top - cap_h

    with Image.open(img_path) as im:
        iw, ih = im.size

    scale_w = avail_w / iw
    scale_h = avail_h / ih
    scale = min(scale_w, scale_h)

    draw_w = int(iw * scale)
    draw_h = int(ih * scale)
    pic_left = int(box_left + pad_x + (avail_w - draw_w) / 2)
    pic_top = int(box_top + pad_top + (avail_h - draw_h) / 2)

    slide.shapes.add_picture(img_path, pic_left, pic_top, width=draw_w, height=draw_h)

    if caption:
        tb_cap = slide.shapes.add_textbox(
            box_left + Inches(0.14), box_top + box_height - Inches(0.38), box_width - Inches(0.28), Inches(0.34)
        )
        tf_cap = tb_cap.text_frame
        tf_cap.word_wrap = True
        tf_cap.margin_left = 0
        tf_cap.margin_right = 0
        tf_cap.margin_top = 0
        p_cap = tf_cap.paragraphs[0]
        p_cap.alignment = PP_ALIGN.CENTER
        add_rich_runs(p_cap, caption, Pt(10), TEXT_MUTED, TEXT_DARK)


def set_notes(slide, script_text, glossary_dict=None):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    content = "======================================================================\n"
    content += "【발표 대본 및 진행 가이드】\n"
    content += "----------------------------------------------------------------------\n"
    content += script_text.strip() + "\n\n"

    if glossary_dict:
        content += "======================================================================\n"
        content += "【핵심 용어 해설】\n"
        content += "----------------------------------------------------------------------\n"
        for term, desc in glossary_dict.items():
            content += f"■ {term}:\n  {desc}\n\n"
        content += "======================================================================\n"

    tf.text = content


def build_all_slides():
    prs = create_presentation()

    # =========================================================================
    # SLIDE 1: 표지
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s1)

    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.45), Inches(0.18), Inches(4.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = PRIMARY_ACCENT
    bar.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(1.2), Inches(1.45), Inches(11.3), Inches(4.5))
    tf1 = tb1.text_frame
    tf1.word_wrap = True

    p0 = tf1.paragraphs[0]
    p0.text = "TDS R325 논문 세미나 | 블록체인 이상 탐지 및 그래프 머신러닝 평가"
    p0.font.name = FONT_NAME
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = PRIMARY_ACCENT
    p0.space_after = Pt(14)

    p1 = tf1.add_paragraph()
    p1.text = "관측 시점과 그래프 크기:\n블록체인 이상 탐지에서 그래프 신경망을 평가하기 위한 단순한 두 가지 요건"
    p1.font.name = FONT_NAME
    p1.font.size = Pt(26)
    p1.font.bold = True
    p1.font.color.rgb = TEXT_DARK
    p1.space_after = Pt(16)

    p2 = tf1.add_paragraph()
    p2.text = "Observation Time and Graph Size: Two Simple Requirements for Evaluating\nGraph Neural Networks in Blockchain Anomaly Detection"
    p2.font.name = FONT_NAME
    p2.font.size = Pt(15)
    p2.font.color.rgb = TEXT_MUTED
    p2.space_after = Pt(28)

    p3 = tf1.add_paragraph()
    p3.text = "TDS R325 논문 소개 세미나 | 2026년 12월 | 청중 이해를 돕는 배경 설명 및 용어 해설 포함"
    p3.font.name = FONT_NAME
    p3.font.size = Pt(12)
    p3.font.bold = True
    p3.font.color.rgb = PRIMARY

    set_notes(s1,
        "안녕하세요, 여러분. 오늘은 새로 정리된 TDS R325 논문의 핵심 내용을 소개해 드리려고 합니다.\n\n"
        "이번 R325 버전에서는 논문의 제목과 서술 구조를 처음 읽는 분들도 한눈에 파악할 수 있도록 두괄식으로 전면 개편하고, "
        "그래프 신경망(GNN)이 왜 실패하거나 성공하는지를 밝히는 새로운 '선형 탐침(Linear Probe)' 진단과 도식(Figure 2)을 추가했습니다.\n\n"
        "블록체인 사기 탐지나 사이버보안 응용이 생소하신 분들도 부담 없이 따라오실 수 있도록, "
        "복잡한 수식보다는 직관적인 개념과 실제 데이터에서 확인된 흥미로운 현상 위주로 쉽게 설명드리겠습니다.",
        {
            "블록체인 이상 탐지 (Blockchain Anomaly Detection)":
                "이더리움이나 BSC 같은 공개 블록체인에 올라온 수많은 토큰 컨트랙트 중에서, 투자자를 속여 자금을 빼돌리는 사기성 컨트랙트(스캠, 러그풀, 폰지 사기)를 자동으로 걸러내는 보안 문제입니다.",
            "그래프 신경망 (GNN, Graph Neural Network)":
                "거래 내역을 점(노드: 지갑 주소)과 선(에지: 토큰 전송)으로 연결된 네트워크로 보고, 이웃 노드들과 정보를 주고받으며(메시지 전달) 패턴을 학습하는 딥러닝 모델입니다.",
            "관측 시점과 그래프 크기 (Observation Time & Graph Size)":
                "이 논문이 제시하는 두 가지 핵심 평가 요건으로, (1) 모든 컨트랙트를 언제 시점으로 잘라 볼 것인지 고정해야 하고, (2) 모델이 그래프의 노드·에지 개수(크기)에 영향을 얼마나 받는지 통제해야 한다는 뜻입니다."
        }
    )

    # =========================================================================
    # SLIDE 2: 핵심 요약 (두괄식)
    # =========================================================================
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s2)
    add_header(s2, "핵심 요약 (두괄식)", "이 논문이 던지는 단순하고 명확한 두 가지 메시지", "블록체인 GNN 벤치마크 점수가 실제로 무엇을 측정하는지 결정하는 두 가지 필수 요건을 밝힙니다.")

    add_stat_card(s2, Inches(0.8), Inches(2.05), Inches(2.75), Inches(1.28), "2.93% → 56.99%", "정렬 시점에 따른 사기 비율", "마지막 전송 vs 첫 전송 정렬 (19.5배)", CORAL, CORAL_LIGHT)
    add_stat_card(s2, Inches(3.78), Inches(2.05), Inches(2.75), Inches(1.28), "0.6418 → 0.9445", "크기 정보 추가 시 GIN AP", "7일 코호트: GIN-0 → GIN-size", PRIMARY_ACCENT, PRIMARY_LIGHT)
    add_stat_card(s2, Inches(6.76), Inches(2.05), Inches(2.75), Inches(1.28), "0.4438 vs 0.4524", "단 4개 개수 LR vs GIN", "아카이브 분할에서 거의 필적", PURPLE, PURPLE_LIGHT)
    add_stat_card(s2, Inches(9.74), Inches(2.05), Inches(2.79), Inches(1.28), "ROC-AUC 0.1088", "비지도 탐지기(DOMINANT)", "우연(0.5)보다 훨씬 낮게 순위 매김", AMBER, AMBER_LIGHT)

    add_card(s2, Inches(0.8), Inches(3.55), Inches(5.7), Inches(3.25), "요건 1. 관측 시점을 고정해야 한다 (H1)", PRIMARY)
    add_bullets_to_card(s2, Inches(0.95), Inches(4.12), Inches(5.4), Inches(2.55), [
        "기존 아카이브의 함정: 완료된 데이터를 **마지막 전송 시각**으로 정렬하면 수명이 긴 정상 토큰만 테스트 집합에 남아 양성 비율이 **2.93%**로 축소됨.",
        "정렬 기준 반전: 같은 24,316개 컨트랙트를 **첫 전송 시각**으로 정렬하면 테스트 양성 비율이 **56.99%**로 정반대 급등함.",
        "해결책 (7일 코호트): 모든 컨트랙트를 첫 전송 후 정확히 **7일** 동안만 관측하는 유한 관측 창 벤치마크를 새로 구축함 (테스트 양성률 **56.16%**)."
    ], font_size=Pt(12))

    add_card(s2, Inches(6.83), Inches(3.55), Inches(5.7), Inches(3.25), "요건 2. 그래프 크기를 통제해야 한다 (H2)", TEAL)
    add_bullets_to_card(s2, Inches(6.98), Inches(4.12), Inches(5.4), Inches(2.55), [
        "풀링의 크기 누락: 흔히 쓰이는 평균·최대 풀링 **GIN-0**은 노드 개수를 직접 받지 못해 7일 코호트에서 AP **0.6418**에 그침.",
        "크기 주입의 위력: 같은 네트워크에 노드·에지 개수를 더하면(**GIN-size**) AP **0.9445**로 회복되고, 아카이브에서는 개수 4개만 쓴 로지스틱 회귀(**0.4438**)가 GIN(**0.4524**)에 근접함.",
        "상호 의존성: 관측 창에 따라 어느 쪽 그래프가 더 큰지 방향까지 반전되므로 두 요건을 함께 보고해야 함."
    ], font_size=Pt(12), bold_color=TEAL)

    add_footer(s2, 2)
    set_notes(s2,
        "R325 논문은 서론 첫 문단과 초록부터 핵심 결론을 먼저 제시하는 두괄식으로 구성되어 있습니다. 이 슬라이드가 논문 전체의 지도 역할을 합니다.\n\n"
        "첫 번째 요건은 '관측 시점을 고정해야 한다'는 것입니다. 똑같은 24,316개의 컨트랙트 데이터를 가지고, 마지막 거래 시점으로 정렬하느냐 첫 거래 시점으로 정렬하느냐만 바꿨는데, "
        "테스트 세트의 사기 비율이 2.93%에서 56.99%로 완전히 다른 문제가 되어버립니다. 그래서 공정한 비교를 위해 모두 첫 거래 후 7일까지만 보는 '7일 코호트'를 만들었습니다.\n\n"
        "두 번째 요건은 '그래프 크기를 통제해야 한다'는 것입니다. 복잡한 GNN 모델이 잘하거나 못하는 이유가 사실은 그래프의 위상(연결 모양)보다 노드와 에지 개수 때문일 수 있습니다. "
        "평균·최대 풀링을 쓰는 표준 GIN은 크기 정보를 놓쳐서 7일 코호트에서 0.6418에 머물지만, 노드·에지 수만 추가해주면 0.9445로 뛰어오릅니다. "
        "또한 기존 아카이브 분할에서는 단순 개수 4개만 쓰는 선형 모델(0.4438)이 딥러닝 GIN(0.4524)을 거의 따라잡습니다.",
        {
            "양성 비율 (Prevalence)":
                "평가 데이터셋 전체에서 우리가 찾아내려는 대상(여기서는 사기성 토큰 컨트랙트)이 차지하는 비율입니다. 무작위로 점수를 매겼을 때의 AP 기준선이 됩니다.",
            "평균 정밀도 (AP, Average Precision)":
                "모델이 위험하다고 높은 순위에 올린 목록 전체에서 실제 사기 컨트랙트가 얼마나 앞쪽에 잘 모여 있는지를 0~1 사이로 요약한 지표입니다.",
            "아카이브 코호트 vs 7일 코호트":
                "아카이브 코호트는 기존 벤치마크 그대로 마지막 전송 시점(tᵢ = lᵢ)까지 전체 이력을 본 데이터이고, 7일 코호트는 첫 전송 후 7일(tᵢ = fᵢ + 7일)까지만 관측한 새 벤치마크입니다."
        }
    )

    # =========================================================================
    # SLIDE 3: 연구 배경
    # =========================================================================
    s3 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s3)
    add_header(s3, "연구 배경", "스마트 컨트랙트 사기 탐지와 기존 GNN 평가의 빈틈", "전송 네트워크는 사기 탐지에 자연스럽게 맞지만, 평가 데이터 구성 방식에 대한 점검이 빠져 있었습니다.")

    add_card(s3, Inches(0.8), Inches(2.05), Inches(5.7), Inches(4.75), "1. 사이버보안 문제: 사기성 토큰 선별(Screening)", PRIMARY)
    add_bullets_to_card(s3, Inches(0.95), Inches(2.65), Inches(5.4), Inches(4.0), [
        "블록체인 사기 유형: 스캠 토큰, **러그풀(Rug Pull)**, 스마트 폰지 사기 등이 공개 블록체인에서 지속적으로 발생함.",
        "자동 선별의 필요성: 매일 수많은 토큰이 배포되므로, 모든 컨트랙트를 사람이 수동 감사하는 것은 불가능하여 ML로 위험 순위를 매김.",
        "전송(Transfer) 그래프 표현: 각 토큰 컨트랙트 내부의 지갑 주소를 **노드**, 토큰 전송 내역을 **방향성 에지**로 구성한 부분 그래프로 학습함.",
        "공개 아카이브의 양면성: 모든 전송에 타임스탬프가 있고 컨트랙트에 레이블이 달려 재현은 쉽지만, 사기가 발견된 정확한 시각은 빠져 있음."
    ], font_size=Pt(12.2))

    add_card(s3, Inches(6.83), Inches(2.05), Inches(5.7), Inches(4.75), "2. 기존 벤치마크 연구가 놓친 두 가지 맹점", CORAL)
    add_bullets_to_card(s3, Inches(6.98), Inches(2.65), Inches(5.4), Inches(4.0), [
        "맹점 ① 어느 시점을 컨트랙트의 시각으로 삼는가?: 컨트랙트는 한순간의 사건이 아니라 일정 기간 활동함. **마지막 전송 시각**으로 정렬하면 아카이브 종료까지 살아남은 컨트랙트만 테스트 집합을 채우고 전체 이력을 보게 됨.",
        "맹점 ② 그래프 크기 효과를 분리했는가?: 수명이 짧은 스캠 토큰과 수명이 긴 정상 토큰은 노드·에지 개수가 크게 다름. 일반 그래프 벤치마크(Shchur 등, Errica 등)에서는 단순 크기 기준선이 GNN에 필적함이 알려짐.",
        "문제 의식: 블록체인 사기 선별 연구에서는 정렬 시점이나 그래프 크기가 점수를 얼마나 좌우하는지 거의 감사하지 않았음."
    ], font_size=Pt(12.2), bold_color=CORAL)

    add_footer(s3, 3)
    set_notes(s3,
        "블록체인 사기 탐지가 사이버보안에서 어떻게 작동하는지 배경부터 살펴보겠습니다.\n\n"
        "이더리움이나 바이낸스 스마트 체인(BSC)에서는 누구나 프로그램 코드인 '스마트 컨트랙트'를 배포해 새로운 암호화폐(토큰)를 만들 수 있습니다. "
        "문제는 투자자가 돈을 넣으면 개발자가 유동성을 한꺼번에 빼서 도망가는 '러그풀', 매도는 막아두고 매수만 가능하게 속이는 '스캠 토큰', 다단계 배당 구조인 '폰지 사기'가 넘쳐난다는 점입니다.\n\n"
        "보안 연구자들은 이 토큰 안에서 누가 누구에게 코인을 보냈는지를 점(지갑)과 선(전송)의 그래프 구조로 만들고, GNN을 학습시켜 의심스러운 토큰의 순위를 매깁니다.\n\n"
        "하지만 공개된 아카이브 데이터를 그대로 갖다 쓸 때 두 가지 함정이 숨어 있습니다. "
        "첫째, 컨트랙트는 여러 날에 걸쳐 활동하는데 '마지막 거래 날'로 시간순 분할을 하면 아카이브 끝까지 살아남은 장수 토큰만 테스트에 몰립니다. "
        "둘째, GNN이 복잡한 자금 세탁 구조를 배운 것인지, 아니면 단순히 '거래 횟수나 참여 지갑 수'라는 그래프 크기만 보고 맞춘 것인지 구분하지 않고 점수를 보고해 왔습니다.",
        {
            "스마트 컨트랙트 (Smart Contract)":
                "블록체인 위에 올라가 정해진 조건대로 자동 실행되는 프로그램 코드입니다. 이 연구에서 분석 단위 하나는 하나의 토큰 컨트랙트 전체 전송 이력입니다.",
            "러그풀 (Rug Pull)":
                "투자자의 자금이 충분히 모이면 토큰 발행자가 거래소 풀에서 자금을 일시에 인출해 잠적하는 대표적인 블록체인 먹튀 사기 수법입니다.",
            "선별 (Screening)":
                "보안 전문가가 모든 대상을 정밀 조사할 수 없으므로, 모델이 부여한 위험 점수 순위대로 상위 후보를 추려 우선 검토하는 작업입니다."
        }
    )

    # =========================================================================
    # SLIDE 4: 연구 질문(RQ)과 데이터셋·실험 환경
    # =========================================================================
    s4 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s4)
    add_header(s4, "연구 목표 및 데이터", "세 가지 연구 질문(RQ)과 다중 체인 GoG 아카이브 점검", "Ethereum·BSC·Polygon의 24,316개 컨트랙트와 2.68억 건 이상의 원천 전송 로그를 바이트 단위로 검증했습니다.")

    add_card(s4, Inches(0.8), Inches(2.05), Inches(5.7), Inches(4.75), "세 가지 연구 질문 (R325 핵심 3기둥)", PRIMARY)
    add_bullets_to_card(s4, Inches(0.95), Inches(2.65), Inches(5.4), Inches(4.0), [
        "**RQ1 (관측 시점):** 컨트랙트를 정렬하는 데 쓰는 시점(마지막 전송 vs 첫 전송)이 학습·검증·테스트 집합의 양성 비율을 어떻게 바꾸는가?",
        "**RQ2 (그래프 크기):** GNN의 그래프 판독(Readout)이 그래프 크기를 직접 받지 않으면 무슨 일이 생기며, 단순한 개수만으로도 성능을 얼마나 얻는가?",
        "**RQ3 (평가 점검):** 독자가 보고된 점수를 올바르게 해석할 수 있으려면 이러한 평가에 어떤 점검과 대조군이 함께 제시되어야 하는가?",
        "구성 원칙: 설계 1(H1)과 설계 2(H2)에서 명시적 예측을 세우고, 결과 절에서 같은 순서로 1:1 검증 수행."
    ], font_size=Pt(12))

    add_card(s4, Inches(6.83), Inches(2.05), Inches(5.7), Inches(4.75), "다중 체인 GoG 데이터셋과 원천 동일성 관문", TEAL)
    add_bullets_to_card(s4, Inches(6.98), Inches(2.65), Inches(5.4), Inches(4.0), [
        "데이터 구성: **24,316개** 레이블된 토큰 컨트랙트 (Ethereum **14,464**개, BSC **7,499**개, Polygon **2,353**개). 범주 0이 양성(사기), 나머지가 비교 클래스.",
        "원천 전수 재검증: 원천 아카이브 **268,282,924개** 전송 행을 모두 다시 읽어 ZIP SHA-256 해시, 첫/마지막 유효 시각, 저장된 텐서와 **100% 일치** 확인 후 실험 시작.",
        "아카이브 종료 시점: 관측된 마지막 전송은 **2024-02-29 23:59:59 UTC** (경험적 종료 시점 b).",
        "소프트웨어·하드웨어: Ubuntu 26.04.1 LTS, **NVIDIA RTX 3090 (24 GB)**, Python 3.14.4, PyTorch 2.14.1, PyG 2.8.0.post1, PyGOD 1.1.0, LightGBM 4.6.0."
    ], font_size=Pt(12), bold_color=TEAL)

    add_footer(s4, 4)
    set_notes(s4,
        "이 연구가 답하고자 하는 세 가지 연구 질문(RQ)과 사용한 데이터를 소개합니다.\n\n"
        "RQ1은 관측 시점 문제, RQ2는 그래프 크기와 판독(Readout) 문제, RQ3은 재사용 가능한 평가 점검 프로토콜입니다. "
        "특히 R325에서는 각 설계에서 먼저 가설과 예측을 구체적으로 적고, 결과에서 하나씩 1:1로 검증하는 엄격한 구조를 취했습니다.\n\n"
        "데이터셋은 공개 벤치마크인 다중 체인 Graphs-of-Graphs(GoG) 아카이브입니다. 이더리움 14,464개, BSC 7,499개, 폴리곤 2,353개 등 총 24,316개의 토큰 컨트랙트가 들어 있고, "
        "원천 파일에는 무려 2억 6,800만 건이 넘는 전송 기록이 담겨 있습니다.\n\n"
        "모델을 하나라도 학습시키기 전에, 저희는 독립적인 읽기 도구를 짜서 2억 6,800만 행을 전부 다시 읽고 해시값과 그래프 텐서가 단 1비트도 틀리지 않는지 '원천 동일성 관문'부터 통과시켰습니다.",
        {
            "다중 체인 (Multi-Chain)":
                "이더리움(Ethereum), 바이낸스 스마트 체인(BSC), 폴리곤(Polygon)처럼 서로 다른 블록체인 네트워크 데이터를 함께 다루는 설정입니다.",
            "원천 동일성 관문 (Source Identity Gate)":
                "실험 결과를 왜곡하는 전처리 오류나 데이터 손실이 없도록, 원시 로그에서 재구성한 그래프 텐서가 기존 벤치마크 텐서와 정확히 일치하는지 사전 검증하는 절차입니다.",
            "경험적 종료 시점 (b)":
                "데이터 수집 아카이브에서 관측된 가장 마지막 전송 시각(2024년 2월 29일 23:59:59 UTC)을 뜻합니다."
        }
    )

    # =========================================================================
    # SLIDE 5: 설계 1: 관측 시점 (H1) & Figure 1
    # =========================================================================
    s5 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s5)
    add_header(s5, "설계 1: 관측 시점 (H1)", "같은 컨트랙트도 '어느 시점'으로 정렬하느냐가 테스트를 결정한다", "정렬 시점이 양성 비율을 5%p 이상 바꾸면, 모든 컨트랙트를 7일간 동일하게 관측하는 7일 코호트를 구축합니다.")

    add_fitted_picture(
        s5, "fig_study_design-1.png",
        Inches(0.8), Inches(2.0), Inches(7.2), Inches(4.85),
        caption="그림 1. 연구 설계 개요: (a) 마지막 vs 첫 전송 정렬, (b) 7일 관측 창, (c) 감사 흐름도"
    )

    add_card(s5, Inches(8.2), Inches(2.0), Inches(4.333), Inches(4.85), "설계 1 (H1) 규칙과 7일 코호트", PRIMARY)
    add_bullets_to_card(s5, Inches(8.35), Inches(2.58), Inches(4.033), Inches(4.15), [
        "**시간 정의:** 컨트랙트 i의 첫 유효 전송을 **fᵢ**, 마지막 유효 전송을 **lᵢ**, 관측 수명을 **Lᵢ = lᵢ − fᵢ**로 정의.",
        "**아카이브 벤치마크:** Cutoff를 마지막 전송(**tᵢ = lᵢ**)으로 두어 전체 이력을 보며 (lᵢ, sample keyᵢ) 순으로 70/15/15 분할.",
        "**사전 결정 규칙:** 정렬 기준을 바꿨을 때 어느 분할이라도 양성 비율이 **5%p 이상** 변하면, 고정 관측 창 코호트를 별도로 구축함.",
        "**7일 코호트 설계:** Cutoff를 **tᵢ = fᵢ + 7일**로 고정하고, 적격성(**fᵢ + 7일 ≤ b**)만 만족하면 7일 전에 끝난 단기 사기 토큰도 모두 유지하여 위상·차수를 재계산함.",
        "**허용 이력:** 모든 그래프 입력은 **tₑ ≤ tᵢ** 전송만 허용하며, 위상은 최근 **128개** 전송 에지, 노드 특징은 차수 로그 3종을 사용."
    ], font_size=Pt(11.3), space_after=Pt(6))

    add_footer(s5, 5)
    set_notes(s5,
        "왼쪽 그림 1은 본 논문의 첫 번째 설계인 '관측 시점 고정'을 직관적으로 보여줍니다.\n\n"
        "(a) 패널을 보시면, 컨트랙트마다 첫 거래(fᵢ)와 마지막 거래(lᵢ) 사이의 길이가 다릅니다. 어떤 것은 며칠 만에 끝나고, 어떤 것은 몇 년을 이어갑니다. "
        "만약 마지막 거래 시각(lᵢ)으로 줄을 세워서 뒤쪽 15%를 테스트 집합으로 자르면, 아카이브 끝 무렵까지 살아남아 있던 긴 수명의 정상 컨트랙트들만 테스트에 들어가게 됩니다. "
        "반면 첫 거래 시각(fᵢ)으로 줄을 세우면 가장 최근에 새로 생긴 컨트랙트들이 테스트 집합에 들어옵니다.\n\n"
        "그래서 저희는 추가 모델을 돌리기 전에 단순한 규칙을 미리 정했습니다. '정렬 기준만 바꿨는데 양성 비율이 5%포인트 이상 달라지면, 관측 기간을 똑같이 고정한 새 코호트를 만든다'는 것입니다.\n\n"
        "(b) 패널이 바로 그렇게 만든 '7일 코호트'입니다. 모든 컨트랙트에 첫 거래 후 딱 7일(tᵢ = fᵢ + 7일)까지의 거래만 허용합니다. "
        "중요한 포인트는, 7일 전에 활동을 멈춘 단기 사기 토큰을 버리지 않고 그대로 포함한다는 점입니다. 그래야 진짜 조기 선별 환경을 평가할 수 있기 때문입니다.",
        {
            "Cutoff (tᵢ)":
                "특정 컨트랙트 i에 대해 모델이 입력으로 볼 수 있는 가장 늦은 허용 시각입니다. 이 시각 이후(tₑ > tᵢ)의 전송은 차단됩니다.",
            "관측 수명 (Observed Lifetime, Lᵢ)":
                "아카이브에서 첫 전송부터 마지막 전송까지의 시간 간격(lᵢ − fᵢ)입니다. 전체 이력이 끝난 뒤에야 알 수 있으므로 모델 입력으로는 절대 쓸 수 없습니다.",
            "보존 그래프 vs 전체 이력":
                "보존 그래프(Retained)는 cutoff 이전 마지막 128개 전송과 그 끝점 노드들이며, 전체 이력(Full-history)은 cutoff까지 관측된 모든 고유 주소와 전송을 뜻합니다."
        }
    )

    # =========================================================================
    # SLIDE 6: 결과 4.1 (H1 검증): 정렬 시점과 생존자 편향
    # =========================================================================
    s6 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s6)
    add_header(s6, "결과 4.1 (H1 검증)", "정렬 시점이 테스트 집합을 바꾸고, 수명 차이가 이를 설명한다", "마지막 전송 정렬에서는 테스트 기간이 단 19시간에 불과하고 수명이 긴 정상 컨트랙트가 집중됩니다.")

    add_fitted_picture(
        s6, "selection_audit-1.png",
        Inches(0.8), Inches(2.0), Inches(5.9), Inches(4.85),
        caption="그림 3. 클래스별 관측 수명 ECDF 및 정렬 기준별 분할 양성 비율 변화"
    )

    add_card(s6, Inches(6.9), Inches(2.0), Inches(5.633), Inches(4.85), "H1 예측 검증: 5%p 규칙을 대폭 초과한 반전", CORAL)
    add_bullets_to_card(s6, Inches(7.05), Inches(2.58), Inches(5.333), Inches(4.15), [
        "**마지막 전송 정렬 (아카이브, 24,316개):**\n Train **39.85%** (6,783/17,021) → Val **8.45%** (308/3,647) → Test **2.93%** (107/3,648).\n (테스트 기간이 **68,230초 = 18시간 57분 10초**에 불과!)",
        "**첫 전송 정렬 (동일 24,316개):**\n Train **14.79%** (2,518/17,021) → Val **71.32%** (2,601/3,647) → Test **56.99%** (2,079/3,648).\n → 양성 비율의 경사가 정반대로 뒤집힘!",
        "**관측 수명(Lᵢ) 중앙값의 극단적 격차:**\n • 양성(사기) 컨트랙트: **0.671일** (약 16시간) | Ethereum **0.525일**\n • 기타(정상) 컨트랙트: **608.447일** (약 1.7년) | Ethereum **717.143일**",
        "**왜 이런 일이 벌어지나?:** 사기 토큰은 금방 활동을 멈추고, 정상 토큰은 아카이브 끝까지 살아남기 때문에 마지막 전송 정렬 시 테스트 구간에 장수 정상 토큰이 몰리는 **표본 선택 편향**이 발생함."
    ], font_size=Pt(11.6), bold_color=CORAL)

    add_footer(s6, 6)
    set_notes(s6,
        "설계 1의 예측 H1을 검증한 결과입니다. 왼쪽 그림과 오른쪽 수치가 정말 극적인 대조를 이룹니다.\n\n"
        "똑같은 24,316개의 컨트랙트를 70% 학습, 15% 검증, 15% 테스트로 나누었을 때 결과를 보겠습니다. "
        "원래 아카이브처럼 '마지막 전송'으로 정렬하면, 학습할 때는 사기 비율이 39.85%인데 테스트 집합에서는 2.93%(107개)로 뚝 떨어집니다. "
        "심지어 테스트 집합에 들어간 3,648개 컨트랙트의 마지막 거래 시각 범위는 아카이브 마지막 날 단 18시간 57분 10초 안에 몰려 있습니다.\n\n"
        "반면 똑같은 데이터를 '첫 전송'으로 정렬하면 어떻게 될까요? 학습은 14.79%, 검증은 71.32%, 테스트는 56.99%(양성 2,079개)로 경사가 완전히 뒤집힙니다. "
        "우리가 정한 5%포인트 규칙을 훨씬 뛰어넘는 54%포인트 차이입니다.\n\n"
        "왼쪽 ECDF 그래프가 그 이유를 설명합니다. 사기 컨트랙트의 수명 중앙값은 고작 0.671일(약 16시간), 이더리움에서는 0.525일(반나절)에 불과하지만, "
        "정상 컨트랙트는 608.4일, 이더리움에서는 717일(거의 2년) 동안 거래가 이어집니다. "
        "그러니 마지막 거래 시각으로 정렬하면 아카이브 끝 무렵에 살아남은 정상 토큰만 테스트 집합으로 걸러져 들어가게 됩니다.",
        {
            "생존자 편향 / 표본 선택 편향 (Sample Selection Bias)":
                "특정 시점까지 살아남은 개체만 추출되거나 정렬 조건이 수명과 얽혀, 테스트 데이터 구성이 실제 모집단과 크게 달라지는 통계적 왜곡입니다.",
            "ECDF (경험적 누적 분포 함수)":
                "각 데이터 값이 특정 기준 이하일 비율을 0에서 1까지 계단 모양 곡선으로 그린 그래프로, 두 집단의 수명 분포 차이를 직관적으로 비교할 수 있습니다.",
            "중앙값 (Median)":
                "데이터를 크기 순으로 나열했을 때 정확히 한가운데에 위치하는 값으로, 극단적인 이상치의 영향을 덜 받아 수명 비교에 적합합니다."
        }
    )

    # =========================================================================
    # SLIDE 7: 결과 4.1 계속: 분기별 구성 변화 & 관측 창 민감도
    # =========================================================================
    s7 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s7)
    add_header(s7, "결과 4.1 (시간·창 민감도)", "시간에 따른 양성 비율 변화와 관측 창(1일~14일) 강건성", "7일 코호트의 테스트 양성률은 56.16%이며, 관측 기간을 1일·3일·7일·14일로 바꿔도 결과 경향은 흔들리지 않습니다.")

    add_fitted_picture(
        s7, "first_time_quarterly_composition-1.png",
        Inches(0.8), Inches(2.0), Inches(5.7), Inches(3.55),
        caption="그림 4. 첫 전송 분기별 체인 구성 및 양성 비율 (Wilson 95% 구간)"
    )

    add_fitted_picture(
        s7, "observation_windows-1.png",
        Inches(6.83), Inches(2.0), Inches(5.7), Inches(3.55),
        caption="그림 5. 관측 창(1, 3, 7, 14일) 변화에 따른 모델 AP 안정성"
    )

    add_card(s7, Inches(0.8), Inches(5.68), Inches(11.733), Inches(1.22), None, PRIMARY, PRIMARY_LIGHT, PRIMARY_ACCENT)
    add_bullets_to_card(s7, Inches(0.95), Inches(5.74), Inches(11.4), Inches(1.1), [
        "**시간·체인별 변화 및 7일 코호트:** 전체 양성 비율은 2023년 1Q **28.39%** → 2Q **59.89%** → 3Q **70.03%**로 상승(Eth 상승, BSC 변동). 7일 코호트는 **24,179개** 유지(137개 제외), 분할 양성률은 Train **14.81%** / Val **70.09%** / Test **56.16%**.",
        "**관측 창 민감도 (1일→14일):** 창이 커져도 테스트 양성률(0.5698→0.5502)과 노드 수 AP(0.9162→0.8910)는 안정적이며, MLP와 GIN-size는 **AP 0.94~0.97** 사이에서 일관되게 유지됨."
    ], font_size=Pt(11.5), space_after=Pt(4))

    add_footer(s7, 7)
    set_notes(s7,
        "첫 전송 시점을 기준으로 데이터를 살펴보면 또 하나의 중요한 사실이 보입니다. 왼쪽 그림 4를 보시면 시간에 따라 체인별 구성과 사기 비율이 계속 변합니다.\n\n"
        "2023년 1분기에 28.39%였던 전체 양성 비율이 2분기 59.89%, 3분기 70.03%로 크게 오르며, 특히 이더리움은 급증하는 반면 BSC는 다르게 움직입니다. "
        "이렇게 구축된 7일 코호트는 아카이브 끝 7일 이내에 시작된 137개만 제외하고 24,179개를 유지하며, 테스트 집합 양성 비율은 56.16%입니다. "
        "따라서 7일 코호트에서 무작위 순위의 AP 기준선은 0.0293이 아니라 0.5616이므로, 두 코호트의 원 AP 숫자를 단순 비교하면 안 됩니다.\n\n"
        "오른쪽 그림 5는 R325에서 4.1절로 재배치된 핵심 강건성 점검입니다. '왜 하필 7일인가?'라는 질문에 답하기 위해 1일, 3일, 7일, 14일로 관측 창을 바꿔가며 반복 실험했습니다. "
        "그 결과 관측 창이 달라져도 크기 정보를 반영한 MLP와 GIN-size 곡선은 0.94~0.97 범위에서 평탄하게 유지되어, 우리의 결과가 7일이라는 숫자 하나에 매인 우연이 아님을 확인했습니다.",
        {
            "Wilson 95% 신뢰구간":
                "비율 데이터를 다룰 때 표본 크기가 작거나 비율이 0 또는 1에 가까워도 안정적으로 계산할 수 있는 이항 비율 신뢰구간 추정법입니다.",
            "적격성 조건 (fᵢ + Δ ≤ b)":
                "모든 컨트랙트에 동일한 Δ일(예: 7일) 관측 기회를 주기 위해, 시작 시점이 아카이브 종료 시점 b보다 최소 Δ일 이상 앞선 컨트랙트만 코호트에 포함시키는 규칙입니다.",
            "무작위 기준선 (Random Baseline AP)":
                "아무런 정보 없이 무작위로 점수를 매겼을 때 얻는 기대 AP 값으로, 정확히 테스트 집합의 양성 비율(Prevalence)과 같습니다."
        }
    )

    # =========================================================================
    # SLIDE 8: 설계 2: 명시적 그래프 크기 (H2) & Figure 2 (R325 신규)
    # =========================================================================
    s8 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s8)
    add_header(s8, "설계 2: 명시적 그래프 크기 (H2)", "왜 GNN은 그래프 크기를 놓칠 수 있으며, 이를 어떻게 통제할까?", "R325에서 신설된 그림 2: 평균·최대 풀링의 구조적 한계와 3가지 GIN 판독(Readout) 비교 설계를 보여줍니다.")

    add_fitted_picture(
        s8, "fig_size_gin-1.png",
        Inches(0.8), Inches(2.0), Inches(7.1), Inches(4.85),
        caption="그림 2 (R325 신설). (a) 평균·최대 풀링의 크기 불변성, (b) 3종 GIN 판독 구조, (c) 코호트별 노드 수 분포"
    )

    add_card(s8, Inches(8.1), Inches(2.0), Inches(4.433), Inches(4.85), "설계 2 (H2) 근거와 3가지 예측", PURPLE)
    add_bullets_to_card(s8, Inches(8.25), Inches(2.58), Inches(4.133), Inches(4.15), [
        "**근거 3가지:**\n (i) 문헌: 크기 기준선이 GNN에 필적함(Shchur 등, GADBench).\n (ii) 데이터: 양성과 정상 컨트랙트의 수명·그래프 규모가 크게 다름.\n (iii) 구조: 그림 2a처럼 모든 노드 차수가 2인 6노드·24노드 고리 그래프에서 **평균·최대 풀링은 똑같은 벡터**를 반환함(Xu 등 2019).",
        "**계획된 3종 GIN 판독 (그림 2b):**\n • **GIN-0:** 2층 GIN + 평균–최대 풀링 (헤드 크기 없음)\n • **GIN-size:** GIN-0 헤드에 표준화 **log(1+|V|), log(1+|E|)** 추가\n • **GIN-sum:** 평균–최대에 합(Sum) 풀링 추가",
        "**계획된 3대 예측 (H2a–c):**\n **(2a)** 개수 모델이 GIN에 근접. **(2b)** 7일에서 GIN-0은 약하고 GIN-size·sum은 MLP 수준 회복. **(2c)** 장기 활동 층에서도 노드 수가 순위 정보 유지."
    ], font_size=Pt(11.1), space_after=Pt(5.5), bold_color=PURPLE)

    add_footer(s8, 8)
    set_notes(s8,
        "이 슬라이드는 R325에서 지도교수님 의견을 반영해 새롭게 추가한 3.4절 '설계 2: 명시적 그래프 크기(H2)'와 새 그림 2입니다.\n\n"
        "왜 그래프 크기가 중요할까요? 왼쪽 그림 2의 (a)를 보시면 한눈에 이해됩니다. 모든 노드가 양옆으로 2개씩 연결된 동그란 고리 그래프가 두 개 있습니다. "
        "하나는 노드가 6개이고 다른 하나는 노드가 24개입니다. 크기가 4배나 다릅니다. "
        "그런데 각 노드의 임베딩 값들의 '평균(Mean)'이나 '최댓값(Max)'을 계산하면 어떻게 될까요? 6개짜리나 24개짜리나 완전히 똑같은 숫자가 나와서 둘을 전혀 구분하지 못합니다! "
        "오직 모든 노드를 더하는 '합(Sum)' 풀링만이 노드 수에 비례해 커집니다. 실제 거래 그래프는 차수 분포도 다르므로 간접적으로 크기를 짐작할 수는 있지만, 직접 크기를 주지 않으면 모델이 이를 안정적으로 쓰기 어렵습니다.\n\n"
        "그래서 그림 (b)처럼 3가지 GIN 구조를 설계했습니다. 기본 평균–최대 풀링만 쓰는 GIN-0, 예측 헤드에 노드·에지 개수의 로그값을 직접 꽂아주는 GIN-size, 그리고 합 풀링을 추가한 GIN-sum입니다. "
        "(c)를 보시면 실제 아카이브와 7일 테스트에서 양성 클래스와 비교 클래스의 노드 수 분포가 뚜렷이 다름을 알 수 있습니다.",
        {
            "그래프 판독 (Readout / Pooling)":
                "GNN이 계산한 개별 노드들의 벡터들을 하나로 모아 그래프 전체를 대표하는 벡터 한 개를 만드는 단계입니다. 평균(Mean), 최대(Max), 합(Sum) 연산이 대표적입니다.",
            "GIN (Graph Isomorphism Network)":
                "이론적으로 그래프 구조 판별력이 가장 높은 GNN 계열 모델 중 하나로, Xu et al. (2019)이 평균·최대 풀링의 크기 한계를 지적하며 합 풀링의 중요성을 보였습니다.",
            "표현 진단 (Representation Diagnostic)":
                "파라미터 수를 똑같이 맞추는 용량 경쟁이 아니라, 모델이 특정 정보(예: 명시적 그래프 크기)에 접근할 수 있는지 여부가 성능 차이를 만드는지 확인하는 통제 실험입니다."
        }
    )

    # =========================================================================
    # SLIDE 9: 통제된 모델 패널 및 비교 설정
    # =========================================================================
    s9 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s9)
    add_header(s9, "모델 및 대조군", "공정한 대조를 위한 4개 모델 군과 동일 조율 예산 설계", "GNN이 단순한 개수 요약이나 표 형식 모델보다 실제로 더 나은지 가리기 위해 4가지 대조군을 통제했습니다.")

    add_card(s9, Inches(0.8), Inches(2.05), Inches(5.7), Inches(2.3), "1. 지도 GNN 패널 (5개 고정 시드)", PURPLE)
    add_bullets_to_card(s9, Inches(0.95), Inches(2.58), Inches(5.4), Inches(1.65), [
        "**주 모델:** GIN-0, GIN-size, GIN-sum, GraphSAGE (너비 48 2층, 드롭아웃 0.3, 체인 원-핫 지시자 포함, 배치 정규화 없음).",
        "**학습:** 가중 이진 교차 엔트로피(BCE, 양성 가중치 w₊ = N₋,tr / N₊,tr), AdamW(lr 10⁻³), 검증 AP 기반 조기 종료(patience 5).",
        "**보조:** Focal loss 행렬, 절대 시간 GATv2, 체인 순환 GRU(Supplement 수록)."
    ], font_size=Pt(11.3), space_after=Pt(4), bold_color=PURPLE)

    add_card(s9, Inches(6.83), Inches(2.05), Inches(5.7), Inches(2.3), "2. 표 형식 (Tabular) 대조군: 24개 요약 특징", PRIMARY)
    add_bullets_to_card(s9, Inches(6.98), Inches(2.58), Inches(5.4), Inches(1.65), [
        "**24개 요약 특징:** 노드·에지 수, 방향 밀도, 보존 차수(진입·진출·전체) 및 전체 이력 차수의 평균·중앙값·최댓값 + 체인 원-핫.",
        "**Summary MLP:** 은닉층 1개(너비 48, ReLU, 드롭아웃 0.3), 신경망과 동일 학습 설정. (비교용으로 크기 제거 21개, 위상 요약 15개 MLP 포함).",
        "**LightGBM & LR:** 결정적 적합. LightGBM은 고정 설정 외에 두 코호트 동일 6셀 검증 그리드(잎 15/31/63, lr 0.03/0.1) 적용."
    ], font_size=Pt(11.3), space_after=Pt(4))

    add_card(s9, Inches(0.8), Inches(4.55), Inches(5.7), Inches(2.3), "3. 단순 개수 대조군 (Count-Only LR)", CORAL)
    add_bullets_to_card(s9, Inches(0.95), Inches(5.08), Inches(5.4), Inches(1.65), [
        "**단일 개수 LR:** Cutoff에서 관측된 **보존 노드 수** 1개, 또는 **보존 에지 수** 1개의 log(1+·) 값만으로 균형 로지스틱 회귀 적합.",
        "**4개 개수 LR:** 보존 노드·에지 수 + 전체 이력 노드·에지 수, 총 4개 값만 사용하는 선형 모델 (그래프 구조·이웃 정보 전혀 미사용)."
    ], font_size=Pt(11.3), space_after=Pt(4), bold_color=CORAL)

    add_card(s9, Inches(6.83), Inches(4.55), Inches(5.7), Inches(2.3), "4. 비지도 이상 탐지기 (Label-Free GAD)", TEAL)
    add_bullets_to_card(s9, Inches(6.98), Inches(5.08), Inches(5.4), Inches(1.65), [
        "**PyGOD 3종:** **DOMINANT**(인접 행렬 복원 오차), **CoLA**(국소 이웃 대조 학습), **OCGNN**(초구 중심 거리). 5 에폭, 5시드(321, 17, 27, 37, 47).",
        "**Isolation Forest:** 200트리 기반 전체 학습(비지도) 및 음성 전용(레이블 참고) 변형.",
        "**엄격 원칙:** 점수 방향은 학습 목적 함수 정의대로 테스트 전에 미리 고정하며 사후 반전 금지."
    ], font_size=Pt(11.3), space_after=Pt(4), bold_color=TEAL)

    add_footer(s9, 9)
    set_notes(s9,
        "모델들이 공정하게 겨룰 수 있도록 4가지 대조군을 촘촘하게 설계했습니다.\n\n"
        "첫 번째 군은 지도 GNN입니다. GIN-0, GIN-size, GIN-sum과 GraphSAGE를 같은 너비(48), 같은 드롭아웃(0.3), 같은 옵티마이저, 같은 5개 시드로 학습시켰습니다. "
        "불균형 데이터를 다루기 위해 양성 가중치를 부여한 가중 BCE 손실함수를 씁니다.\n\n"
        "두 번째 군은 그래프 연결 구조를 직접 쓰지 않고 표 형태로 요약한 24개 수치만 입력받는 MLP, LightGBM, 로지스틱 회귀(LR)입니다. "
        "R325에서는 LightGBM과 신경망(GIN-size, MLP)이 불공정한 튜닝 혜택을 받지 않도록 동일한 그리드 탐색 예산도 맞추어 검증했습니다.\n\n"
        "세 번째 군은 극단적으로 단순한 '개수 대조군'입니다. 이웃이 어떻게 연결되었는지 전혀 모르고, 오직 노드 수나 에지 수 1~4개 숫자만 넣어주는 로지스틱 회귀입니다.\n\n"
        "네 번째 군은 정답 레이블 없이 이상치를 찾는 비지도 그래프 탐지기 3종(DOMINANT, CoLA, OCGNN)과 Isolation Forest입니다. "
        "테스트 점수를 보고 해석을 끼워 맞추는 일을 막기 위해, '점수가 높을수록 이상하다'는 방향 규칙을 실험 전에 고정했습니다.",
        {
            "가중 이진 교차 엔트로피 (Weighted BCE)":
                "사기(양성) 데이터가 적을 때 모델이 전부 정상으로 찍는 것을 막기 위해, 양성 오답에 음성 대 양성 비율(w₊)만큼 더 큰 벌점을 주는 손실 함수입니다.",
            "조기 종료 (Early Stopping)":
                "학습 데이터에 과적합되기 전에 검증 데이터의 AP 점수가 더 이상 오르지 않으면(여기서는 5 에폭 연속 개선 없음) 학습을 멈추고 최고 체크포인트를 선택하는 기법입니다.",
            "차수 (Degree)":
                "그래프에서 한 지갑 노드와 연결된 전송 에지의 개수입니다. 들어오는 전송(in-degree), 나가는 전송(out-degree), 합산(total)으로 구분합니다."
        }
    )

    # =========================================================================
    # SLIDE 10: 결과 4.2 (7일 코호트의 H2) & readout_size Figure 6 (R325 신규)
    # =========================================================================
    s10 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s10)
    add_header(s10, "결과 4.2 (H2 검증 — 7일 코호트)", "7일 코호트: 명시적 크기를 주면 GIN 격차가 사라진다", "평균·최대 GIN-0(AP 0.6418)은 크기를 반영한 GIN-size(0.9445)와 GIN-sum(0.9529) 앞에서 0.30 이상 회복됩니다.")

    add_fitted_picture(
        s10, "readout_size-1.png",
        Inches(0.8), Inches(2.0), Inches(6.1), Inches(4.85),
        caption="그림 6 (R325 신설). 양 코호트에서 GIN 판독·MLP·4개 개수 LR의 AP 비교 (점선: 테스트 양성률)"
    )

    add_card(s10, Inches(7.1), Inches(2.0), Inches(5.433), Inches(4.85), "예측 2b 검증: 크기 정보가 결정한 +0.3027 차이", PRIMARY)
    add_bullets_to_card(s10, Inches(7.25), Inches(2.58), Inches(5.133), Inches(4.15), [
        "**기준선 (테스트 양성률 = 56.16%):** 무작위 순위의 AP는 0.5616임.",
        "**표준 GIN-0의 부진:** 평균–최대 풀링 GIN-0의 평균 AP는 **0.6418 ± 0.0630**으로 무작위보다 고작 +0.0802 높을 뿐임.",
        "**크기 주입의 극적 회복:**\n • **GIN-size** (헤드에 log|V|, log|E| 추가): AP **0.9445 ± 0.0183** (**+0.3027 급등!**)\n • **GIN-sum** (합 풀링 추가): AP **0.9529 ± 0.0010**",
        "**표 형식 & 단순 개수 대조군:**\n • **Summary MLP (24개):** **0.9582** (명시적 크기 제거 21개: **0.9054**)\n • **LightGBM (검증 그리드):** **0.9632** (최고)\n • **보존 노드 수 LR (단 1개!):** **0.8943** / **4개 개수 LR:** **0.8595**",
        "**통계적 유의성:** 계획된 4개 대비 모두 컨트랙트 및 UTC 일 단위 블록 재표집 양쪽에서 통계적으로 검출됨."
    ], font_size=Pt(11.3), space_after=Pt(5))

    add_footer(s10, 10)
    set_notes(s10,
        "이제 설계 2의 예측을 7일 코호트에서 검증한 결과입니다. 왼쪽 그림 6은 R325에서 그림 2와 짝을 이루도록 새로 만든 막대그래프입니다.\n\n"
        "오른쪽 위 패널(7일 코호트)을 보시면 화살표가 극적인 차이를 가리킵니다. "
        "표준적인 평균–최대 풀링 GIN-0은 AP가 0.6418에 머물러, 동전 던지기 수준(0.5616)보다 겨우 0.08 높은 참담한 성적을 보였습니다. "
        "반면, 24개 요약 수치만 쓰는 MLP는 0.9582, LightGBM은 0.9632를 기록했습니다.\n\n"
        "왜 이런 거대한 격차가 생겼을까요? 아키텍처의 메시지 전달 능력이 부족해서가 아니었습니다. "
        "똑같은 GIN-0 네트워크의 마지막 예측 헤드에 노드 수와 에지 수 딱 두 개의 숫자를 직접 이어 붙여준 'GIN-size'를 보십시오. "
        "AP가 0.6418에서 0.9445로 무려 +0.3027이나 수직 상승했습니다! 합 풀링을 추가한 GIN-sum 역시 0.9529로 MLP 수준을 완벽히 회복했습니다.\n\n"
        "심지어 노드 개수 단 하나만 쓴 로지스틱 회귀가 0.8943을 기록했고, MLP에서도 명시적 크기 피처 3개를 빼면 AP가 0.9582에서 0.9054로 떨어집니다. "
        "즉, 7일 코호트에서 GIN-0과 표 형식 모델 사이의 격차 대부분은 그래프 크기 접근성 때문이었습니다.",
        {
            "AP 향상분 (AP Lift)":
                "모델이 기록한 AP 점수에서 무작위 순위 기준선(테스트 양성 비율)을 뺀 값입니다. 데이터셋의 양성 비율이 56%로 높을 때는 원 AP 대신 AP lift를 함께 봐야 실제 개선폭이 보입니다.",
            "점수 교환 검정 & UTC 일 단위 블록 부트스트랩":
                "모델 간 AP 차이가 우연이 아닌지 확인하는 통계 검정 방법입니다. 특히 같은 날짜(UTC 하루)에 등장한 컨트랙트들을 한 블록으로 묶어 재표집함으로써 시간적 군집 의존성을 보정했습니다.",
            "Holm 보정 (Holm-Bonferroni Correction)":
                "여러 가설을 동시에 통계 검정할 때 우연히 유의하게 나오는(제1종 오류) 확률이 커지는 것을 막기 위해 p-값 임계치를 엄격하게 조정하는 다중 비교 보정법입니다."
        }
    )

    # =========================================================================
    # SLIDE 11: 결과 4.3 (아카이브 코호트의 H2)
    # =========================================================================
    s11 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s11)
    add_header(s11, "결과 4.3 (H2 검증 — 아카이브 코호트)", "아카이브 코호트: 단순 개수 4개가 GIN에 거의 필적한다", "테스트 양성 비율 2.93% 환경에서 개수 4개만 쓴 LR(0.4438)이 GIN(0.4524)을 따라잡았으며, 크기 추가 이득은 작았습니다.")

    add_stat_card(s11, Inches(0.8), Inches(2.05), Inches(2.75), Inches(1.28), "0.4524", "가중 BCE GIN", "2계층 그래프 신경망 (5시드)", PURPLE, PURPLE_LIGHT)
    add_stat_card(s11, Inches(3.78), Inches(2.05), Inches(2.75), Inches(1.28), "0.4751", "Summary MLP", "24개 요약 특징 (GIN 상회)", PRIMARY_ACCENT, PRIMARY_LIGHT)
    add_stat_card(s11, Inches(6.76), Inches(2.05), Inches(2.75), Inches(1.28), "0.4438", "4개 개수 LR", "노드·에지 수 4개만 사용!", CORAL, CORAL_LIGHT)
    add_stat_card(s11, Inches(9.74), Inches(2.05), Inches(2.79), Inches(1.28), "0.4793", "GIN-size (+0.027)", "아카이브에선 추가 이득 작음", TEAL, TEAL_LIGHT)

    add_card(s11, Inches(0.8), Inches(3.55), Inches(5.7), Inches(3.25), "예측 2a 적중: 단순 개수가 지배하는 신호", CORAL)
    add_bullets_to_card(s11, Inches(0.95), Inches(4.12), Inches(5.4), Inches(2.55), [
        "**4개 개수 LR (AP 0.4438, ROC-AUC 0.9001):** 그래프 구조 없이 cutoff 시점의 보존·전체 이력 노드/에지 수 4개만으로 가중 BCE GIN(**0.4524**)에 거의 필적함.",
        "**보존 노드 수 1개 LR (AP 0.2354):** 테스트 양성률(0.0293) 대비 약 8배 높은 AP (+0.2061 향상) 달성.",
        "**표 형식 대조군:** Summary MLP(**0.4751**)가 GIN을 앞서고, LightGBM은 고정 **0.4015** / 그리드 **0.3887**, GraphSAGE는 **0.3114** 기록.",
        "**교훈:** 아카이브에서 GIN이 얻은 점수를 순수 '메시지 전달'만의 공로로 해석할 수 없음."
    ], font_size=Pt(11.6), bold_color=CORAL)

    add_card(s11, Inches(6.83), Inches(3.55), Inches(5.7), Inches(3.25), "예상 밖의 발견: 왜 아카이브 GIN-size는 조금만 올랐나?", PRIMARY)
    add_bullets_to_card(s11, Inches(6.98), Inches(4.12), Inches(5.4), Inches(2.55), [
        "**예측하지 못했던 결과:** 7일 코호트와 달리 아카이브 코호트에서 GIN-size는 **0.4793 (+0.027)**, GIN-sum은 **0.4438 (−0.009)**으로 변화가 작았음.",
        "**왜 이런 차이가 생겼는가?:** 7일 코호트는 노드 특징이 초기 7일만 요약하는 반면, 아카이브 코호트는 노드 특징(차수 로그)이 **전체 이력**을 요약함.",
        "**사후 가설 수립:** 아카이브 GIN은 이미 노드 차수 분포를 통해 그래프 크기를 간접적으로 읽고 있기 때문에 명시적 크기를 더해도 추가 이득이 적지 않을까?",
        "→ **R325 신규 진단(다음 슬라이드):** 학습 없는 선형 탐침으로 이 기전을 직접 검증함!"
    ], font_size=Pt(11.6))

    add_footer(s11, 11)
    set_notes(s11,
        "이번에는 기존 아카이브 코호트(테스트 양성 비율 2.93%)에서 예측 2a를 검증한 결과입니다.\n\n"
        "가중 BCE GIN의 AP는 0.4524, 24개 요약 특징만 쓴 MLP는 0.4751로 MLP가 앞섭니다. 그런데 빨간색 카드의 '4개 개수 LR'을 보십시오. "
        "그래프 모양이나 메시지 전달을 전혀 쓰지 않고, 오직 '노드가 몇 개고 에지가 몇 개인가' 숫자 4개만 넣은 선형 모델이 AP 0.4438을 기록해 GIN(0.4524)을 거의 따라잡았습니다! "
        "심지어 보존된 노드 수 단 1개만 써도 AP 0.2354로 무작위 기준(0.0293)의 8배를 맞춥니다. 이는 아카이브에서도 신호의 대부분이 단순 크기에 들어 있음을 보여줍니다.\n\n"
        "그런데 여기서 한 가지 예상 밖의 의문이 생겼습니다. 7일 코호트에서는 GIN에 크기를 주자마자 0.30이나 폭등했는데, 왜 아카이브 코호트에서는 GIN-size가 0.4793으로 고작 +0.027만 오르고 GIN-sum은 비슷했을까요?\n\n"
        "논문은 이 지점을 숨기지 않고 '예측하지 못했다'고 솔직하게 밝힌 뒤, 그 이유를 밝히기 위한 사후 선형 탐침 진단을 수행했습니다. 다음 슬라이드에서 그 놀라운 원인을 보시겠습니다.",
        {
            "메시지 전달 (Message Passing) vs 크기 요약":
                "GNN이 이웃 간 복잡한 연결 패턴을 학습해 성능을 낸 것인지, 아니면 단순히 그래프가 얼마나 큰지(노드/에지 수)를 간접적으로 요약해서 낸 것인지를 구분하는 것이 이 비교의 핵심입니다.",
            "사후 해석 (Post-hoc Explanation)":
                "실험 전 가설과 달리 관측된 현상을 설명하기 위해, 기존 체크포인트를 재학습하지 않고 추가 진단으로 원인을 분석하고 이를 연구의 한계로 투명하게 기록하는 절차입니다.",
            "GraphSAGE":
                "이웃 노드의 특징을 샘플링하여 집계(여기서는 평균–최대 풀링)하는 대표적인 귀납적(Inductive) GNN 모델입니다."
        }
    )

    # =========================================================================
    # SLIDE 12: R325 신규 핵심 진단: 사후 선형 탐침 (P1-1 Size Probe)
    # =========================================================================
    s12 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s12)
    add_header(s12, "R325 신규 진단 (학습 없음)", "선형 탐침(Linear Probe)으로 밝힌 GIN-0의 크기 기전 차이", "고정된 체크포인트의 임베딩을 재학습 없이 탐침한 결과, 7일 GIN-0은 크기 대응이 미래 테스트로 전이되지 못했습니다.")

    add_card(s12, Inches(0.8), Inches(2.05), Inches(5.7), Inches(3.25), "진단 A: 7일 코호트 GIN-0 (테스트 전이 붕괴)", CORAL, CORAL_LIGHT, CORAL)
    add_bullets_to_card(s12, Inches(0.95), Inches(2.6), Inches(5.4), Inches(2.55), [
        "**크기 복원 릿지 R²:** 학습 분할에서는 임베딩이 그래프 크기를 잘 따라감(**R² = 0.890**). 그러나 검증(**−2.134**)과 테스트(**−0.641**)에서는 **복원 불가로 붕괴**!",
        "**레이블 신호(탐침 vs 헤드):** 임베딩 자체에는 미래로 전이되는 레이블 신호가 남아 있음(**로지스틱 탐침 ROC-AUC 0.695**). 반면 모델 자신의 헤드는 **0.517**에 그침.",
        "**해석:** 7일 GIN-0은 학습 기간에 묶인 방식으로만 크기를 인코딩해 테스트에서 무너지며, 명시적 크기 경로(GIN-size)가 이를 즉시 해결함."
    ], font_size=Pt(11.6), bold_color=CORAL)

    add_card(s12, Inches(6.83), Inches(2.05), Inches(5.7), Inches(3.25), "진단 B: 아카이브 코호트 GIN (부분 복원 유지)", TEAL, TEAL_LIGHT, TEAL)
    add_bullets_to_card(s12, Inches(6.98), Inches(2.6), Inches(5.4), Inches(2.55), [
        "**크기 복원 릿지 R²:** 학습(**0.788**) → 검증(**0.683**) → 테스트(**0.524**)로 테스트에서도 크기를 **부분적으로 복원** 가능함.",
        "**레이블 신호(탐침 vs 헤드):** 탐침 ROC-AUC **0.834**, 모델 헤드 **0.912**로 헤드까지 신호가 온전히 이어짐.",
        "**해석:** 아카이브에서는 노드 특징 자체가 완전한 이력을 요약하므로 평균–최대 GIN도 이미 크기를 간접 활용할 수 있어, 명시적 크기를 더해도 추가 이득(+0.027)이 작음."
    ], font_size=Pt(11.6), bold_color=TEAL)

    add_card(s12, Inches(0.8), Inches(5.48), Inches(11.733), Inches(1.42), "선형 탐침(Linear Probe) 설계의 엄격성 (R325 프로토콜 사전 고정 및 투명성 기록)", PRIMARY)
    add_bullets_to_card(s12, Inches(0.95), Inches(5.94), Inches(11.4), Inches(0.9), [
        "고정된 GIN-0 체크포인트의 풀링 임베딩에서 학습 컨트랙트만으로 **릿지 회귀**(log(1+|V|) 예측)와 **로지스틱 회귀**(레이블 예측)를 적합 (재학습 없음). 판정 규칙(D1–D3)과 입력 해시를 실행 전 사전 고정(`protocol_freeze_325.json`)하고, float32 미세 잡음에 따른 게이트 수정 이력도 투명하게 공개함."
    ], font_size=Pt(11.2))

    add_footer(s12, 12)
    set_notes(s12,
        "이 슬라이드는 R325에서 새로 추가된 '학습 없는 선형 탐침(Linear Probe)' 진단 결과입니다. 방금 전 슬라이드의 미스터리를 완벽하게 풀어줍니다.\n\n"
        "선형 탐침이란, 이미 학습이 끝나 가중치가 고정된 GIN-0 모델에서 중간 결과물인 '그래프 임베딩 벡터'를 뽑아낸 뒤, 이 벡터 안에 '그래프 크기 정보'와 '정답 레이블 정보'가 얼마나 들어있는지 릿지 회귀와 로지스틱 회귀로 검사하는 방법입니다.\n\n"
        "결과가 극명하게 갈렸습니다. 왼쪽 7일 코호트 GIN-0을 보십시오. 학습 데이터 안에서는 임베딩이 그래프 크기를 R² 0.890 수준으로 잘 반영합니다. "
        "그런데 시간이 흐른 뒤 검증(−2.134)과 테스트(−0.641) 집합으로 가자 크기 복원력이 완전히 무너집니다! "
        "흥미롭게도 임베딩 안에는 레이블 신호가 남아 있지만(탐침 ROC-AUC 0.695), 모델 자신의 분류 헤드는 이를 전혀 쓰지 못했습니다(0.517). 그래서 헤드에 직접 크기 피처를 넣어준 GIN-size가 0.94까지 회복된 것입니다.\n\n"
        "반면 오른쪽 아카이브 GIN은 테스트에서도 크기를 R² 0.524로 부분 복원할 수 있었고, 헤드 역시 0.912로 잘 작동했습니다. 이미 간접적으로 크기를 읽고 있었기 때문에 명시적 크기를 얹어줘도 큰 변화가 없었던 것입니다.",
        {
            "선형 탐침 (Linear Probing)":
                "이미 학습된 딥러닝 모델의 가중치를 동결(Freeze)한 상태에서 중간층 임베딩 벡터만을 추출해, 단순 선형 회귀나 로지스틱 회귀를 돌려 그 안에 특정 개념(예: 노드 개수)이 인코딩되어 있는지 검사하는 해석 기법입니다.",
            "결정 계수 (R²)":
                "회귀 모델이 타깃 변수(여기서는 log(1+|V|))의 분산을 얼마나 설명하는지 나타내는 지표입니다. 1에 가까우면 완벽히 예측하고, 0 이하(음수)면 평균값으로 찍는 것보다도 못해 복원이 완전히 실패했음을 뜻합니다.",
            "릿지 회귀 (Ridge Regression)":
                "선형 회귀에 L2 정규화를 더해 과적합을 방지하는 안정적인 연속값 예측 모델입니다."
        }
    )

    # =========================================================================
    # SLIDE 13: 결과 4.4 (H2c) & 관측 창이 크기의 의미를 바꾼다
    # =========================================================================
    s13 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s13)
    add_header(s13, "결과 4.4 (H2c & 크기 방향 반전)", "크기는 수명만이 아니며, 관측 창이 크기의 의미를 뒤집는다", "7일 이상 장수한 컨트랙트 안에서도 노드 수는 유효하며, 코호트에 따라 어느 쪽 그래프가 더 큰지가 정반대로 바뀝니다.")

    add_card(s13, Inches(0.8), Inches(2.05), Inches(5.7), Inches(4.75), "1. H2c 검증: 수명(Lᵢ ≥ 7일)을 통제해도 크기 정보 유지", PRIMARY)
    add_bullets_to_card(s13, Inches(0.95), Inches(2.65), Inches(5.4), Inches(4.0), [
        "**왜 확인하는가?:** 양성(사기) 토큰은 수명이 짧기 때문에, 모델이 크기만 보고 '수명이 짧은 토큰'을 골라내는 것은 아닌지 의심할 수 있음.",
        "**사후 활동 기간 층화(Lᵢ ≥ 7일):** 7일 테스트 중 최소 7일 이상 활동한 컨트랙트 **1,929개**만 추려냄 (양성 **379개**, 양성률 **19.65%**).",
        "**이 층 안에서의 성능 (재학습 없이 점수 제한):**\n • **보존 노드 수 LR (1개):** AP **0.4175** (ROC-AUC 0.5926, AP 향상 **+0.2210**)\n • **Summary MLP:** AP **0.5834** (ROC-AUC 0.8013)\n • **가중 BCE GIN (초기 7일):** AP **0.2827**",
        "**결론 (예측 2c 적중):** 노드 수는 단순 수명을 넘어서는 순위 정보를 유지하며, MLP의 추가 우위는 24개 요약 특징의 폭을 반영함 (층 소속 자체는 미래 정보이므로 진단 전용)."
    ], font_size=Pt(11.6))

    add_card(s13, Inches(6.83), Inches(2.05), Inches(5.7), Inches(4.75), "2. R325 핵심 발견: 관측 창에 따른 크기 방향 반전 (D1)", PURPLE)
    add_bullets_to_card(s13, Inches(6.98), Inches(2.65), Inches(5.4), Inches(4.0), [
        "**보존 노드 수(최근 128 전송) 테스트 중앙값:**\n 두 코호트 모두 양성이 더 많음 (아카이브 **91 vs 54**, 7일 **166 vs 28**).",
        "**전체 이력 노드 수 테스트 중앙값 (방향 정반대 반전!):**\n • **아카이브 테스트:** 양성 **530** vs 기타 **2,223** → **양성이 더 작음!**\n   (정상 토큰이 수년간 거래를 계속 누적했기 때문)\n • **7일 테스트:** 양성 **534** vs 기타 **42** → **양성이 훨씬 큼!**\n   (사기 토큰이 초기 며칠 안에 집중적으로 거래를 몰아서 일으켰기 때문)",
        "**핵심 교훈:** 아카이브 학습 분할에서는 전체 이력 크기가 클래스를 구분 못함(ROC-AUC 0.497). 즉 **관측 창 없이는 크기 효과를, 크기 통제 없이는 관측 창 효과를 해석할 수 없음!**"
    ], font_size=Pt(11.6), bold_color=PURPLE)

    add_footer(s13, 13)
    set_notes(s13,
        "4.4절에서는 크기 효과가 단순히 '수명이 짧다'는 사실과 똑같은 것인지, 그리고 두 설계가 왜 서로를 꼭 필요로 하는지를 검증합니다.\n\n"
        "왼쪽 카드를 보시면, 7일 테스트 데이터 중에서 '적어도 7일 이상 계속 살아남아 활동한 컨트랙트' 1,929개만 골라내어 점수를 확인해 보았습니다. "
        "여기에는 하루 만에 도망간 초단기 사기 토큰이 하나도 없고, 양성 비율은 19.65%입니다. "
        "그런데 이 안에서도 보존 노드 수 단 1개만 쓰는 로지스틱 회귀가 AP 0.4175(+0.2210 향상)를 기록했고, MLP는 0.5834를 기록했습니다. "
        "즉, 그래프 크기는 단순히 '수명이 짧다'는 정보 그 이상의 행동 신호를 담고 있습니다.\n\n"
        "오른쪽 카드는 R325가 특히 강조하는 통합 인사이트입니다. 두 코호트의 테스트 집합에서 '전체 이력 노드 수 중앙값'을 비교해 보았더니 방향이 완전히 정반대였습니다! "
        "아카이브에서는 정상 토큰이 수년간 거래가 쌓여서 양성이 더 작고(530 vs 2,223), 7일 코호트에서는 사기 토큰이 초반 일주일에 거래를 몰아쳐서 양성이 압도적으로 큽니다(534 vs 42). "
        "결국 관측 창이 무엇이냐에 따라 크기의 의미가 반대로 뒤집히므로, 관측 시점과 그래프 크기는 반드시 함께 보고해야 합니다.",
        {
            "층화 분석 (Stratified Analysis)":
                "전체 데이터를 특정 조건(여기서는 관측 수명 Lᵢ ≥ 7일)을 기준으로 하위 집단으로 나눈 뒤, 그 하위 집단 내부에서도 모델의 변별력이 유지되는지 점검하는 분석입니다.",
            "교란 변수 (Confounding Variable)":
                "입력 변수와 결과 변수 양쪽 모두에 영향을 주어 가짜 상관관계를 만드는 제3의 요인입니다. 여기서는 수명 차이가 그래프 크기와 레이블 사이를 교란할 수 있어 이를 분리 검증했습니다.",
            "기간 오라클 (Span Oracle)":
                "전체 아카이브 사후 정보인 Lᵢ를 이용해 −log(1+Lᵢ)로 순위를 매기는 가상의 점수로, 7일 테스트에서 AP 0.9464에 이르나 미래 정보이므로 배치 모델에는 절대 쓸 수 없습니다."
        }
    )

    # =========================================================================
    # SLIDE 14: 결과 4.5 강건성 (1): 양성 비율 맞춤 비교 & 목록 앞부분 성능
    # =========================================================================
    s14 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s14)
    add_header(s14, "결과 4.5 강건성 (1)", "양성 비율(2.93%)을 맞춘 비교와 목록 앞부분(Top 1%) 경쟁력", "두 코호트의 양성 비율을 똑같이 2.93%로 맞추면 GIN-0은 무너지고 크기 반영 모델만 생존하며, 상위 1%에서는 단순 모델도 최상위입니다.")

    add_stat_card(s14, Inches(0.8), Inches(2.05), Inches(2.75), Inches(1.28), "0.0631", "7일 GIN-0 (2.93% 맞춤)", "무작위(0.0293)와 불과 +0.03 차", CORAL, CORAL_LIGHT)
    add_stat_card(s14, Inches(3.78), Inches(2.05), Inches(2.75), Inches(1.28), "0.6755", "7일 GIN-size (맞춤)", "순위 품질 대폭 유지!", PRIMARY_ACCENT, PRIMARY_LIGHT)
    add_stat_card(s14, Inches(6.76), Inches(2.05), Inches(2.75), Inches(1.28), "0.7122", "7일 MLP (맞춤)", "GIN-sum 0.7376 / LGBM 0.7409", TEAL, TEAL_LIGHT)
    add_stat_card(s14, Inches(9.74), Inches(2.05), Inches(2.79), Inches(1.28), "0.6121", "노드 수 LR (맞춤)", "단 1개 개수만으로도 0.61 초과", PURPLE, PURPLE_LIGHT)

    add_card(s14, Inches(0.8), Inches(3.55), Inches(5.7), Inches(3.25), "양성 비율 맞춤 서브샘플링 (200회 층화 추출)", PRIMARY)
    add_bullets_to_card(s14, Inches(0.95), Inches(4.12), Inches(5.4), Inches(2.55), [
        "**왜 필요한가?:** 아카이브(2.93%)와 7일(56.16%)은 양성 비율이 달라 원 AP를 직접 비교할 수 없음. 따라서 클래스 층화 비복원 추출 200회로 둘 다 **약 2.93%**로 맞춤(기술적 민감도 분석).",
        "**극명한 대비:** 2.93% 희소 환경으로 내리자 **7일 GIN-0은 AP 0.0631**로 급락한 반면, **GIN-size(0.6755), GIN-sum(0.7376), MLP(0.7122), LightGBM(0.7409)**은 높은 순위력을 유지함."
    ], font_size=Pt(11.6))

    add_card(s14, Inches(6.83), Inches(3.55), Inches(5.7), Inches(3.25), "상위 1% 경보 예산 & 하이퍼파라미터 조율 예산 일치", TEAL)
    add_bullets_to_card(s14, Inches(6.98), Inches(4.12), Inches(5.4), Inches(2.55), [
        "**7일(2.93% 맞춤) 상위 1% 경보 17개 예산 (무작위 0.50개):**\n • **노드 수 LR(1개):** **16.45개** | **LightGBM:** **16.06개** | **MLP:** **16.59개**\n • GIN-0은 고작 **1.98개**! (아카이브 경보 37개에서는 GIN 20.90 vs MLP 22.91).",
        "**조율 예산 맞춤 (재적합 검증):** LightGBM 6셀 그리드(아카이브 0.3887 vs 고정 0.4015), 신경망 12셀 단기 탐색 후 장기 재적합에서도 **아카이브 0.4539(GIN-size) vs 0.5202(MLP), 7일 0.9556 vs 0.9573**으로 결론 동일."
    ], font_size=Pt(11.6), bold_color=TEAL)

    add_footer(s14, 14)
    set_notes(s14,
        "앞에서 7일 코호트는 양성 비율이 56.16%이고 아카이브는 2.93%라서 원 AP 숫자를 나란히 비교할 수 없다고 말씀드렸습니다. "
        "그래서 4.5절 강건성 분석에서는 고정된 모델 점수들을 가지고, 두 코호트 모두 사기 비율이 똑같이 2.93%가 되도록 음성 표본 비율을 맞춘 테스트 부분표본을 200번씩 추출해 재평가했습니다.\n\n"
        "결과를 보십시오. 56%에서는 그럭저럭 0.64처럼 보이던 7일 GIN-0이, 현실적인 2.93% 희소 환경으로 내려오자 AP 0.0631로 무작위 수준(0.0293) 바로 코앞까지 떨어졌습니다. "
        "반면 크기를 아는 GIN-size(0.6755), GIN-sum(0.7376), MLP(0.7122), LightGBM(0.7409)은 높은 정밀도를 지켜냈습니다.\n\n"
        "더 재미있는 점은 오른쪽 카드의 '상위 1% 경보 17개 예산' 결과입니다. 가장 의심스러운 17개를 뽑아서 몇 개나 진짜 사기인지 세어보았더니, "
        "노드 수 단 1개만 쓴 로지스틱 회귀가 평균 16.45개를 적중시켜 24개 특징을 다 쓴 MLP(16.59)와 LightGBM(16.06)과 오차 범위 내에서 대등했습니다! "
        "즉, 목록 맨 앞단에서는 단순 개수 기준선이 최상위 모델과 맞먹을 만큼 강력합니다.",
        {
            "클래스 층화 추출 (Class-Stratified Sampling)":
                "전체 모집단에서 각 클래스(양성/음성)가 목표 비율(여기서는 2.93%)을 정확히 맞추도록 비복원 추출하는 통계적 재표집 방식입니다.",
            "하이퍼파라미터 조율 그리드 (Tuning Grid)":
                "특정 모델에만 유리한 설정을 썼다는 비판을 피하기 위해, 비교 대상 모델들(LightGBM 6셀, 신경망 GIN-size vs MLP 12셀)에 동일한 탐색 예산을 배정해 검증 AP로 최적 설정을 고르는 절차입니다.",
            "목록 앞부분 성능 (Top-k Yield)":
                "전체 데이터에 대한 종합 점수(AP)와 별개로, 실무자가 실제로 클릭해서 검토할 최상위 소수(예: 상위 1%) 안에 정답이 몇 개나 들어 있는지를 따지는 실용적 성능입니다."
        }
    )

    # =========================================================================
    # SLIDE 15: 결과 4.5 강건성 (2): 체인별 격차, 검토 예산, 확률 보정
    # =========================================================================
    s15 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s15)
    add_header(s15, "결과 4.5 강건성 (2)", "다중 체인 편차, 실무 검토 예산(Alert Budget), 확률 보정", "전체 평균 AP 뒤에는 체인별 큰 성능 격차가 숨어 있으며, 온도 스케일링 보정은 순위는 보존하되 NLL을 늘릴 수도 있습니다.")

    add_card(s15, Inches(0.8), Inches(2.05), Inches(5.7), Inches(4.75), "1. 체인별 성능 격차 & 고정 경보 예산", PRIMARY)
    add_bullets_to_card(s15, Inches(0.95), Inches(2.65), Inches(5.4), Inches(4.0), [
        "**7일 테스트 체인별 AP (큰 격차 존재):**\n • **Ethereum** (n=2,637, 양성 1,800): GIN-size **0.9743** / MLP **0.9813** / LGBM **0.9859**\n • **BSC** (n=818, 양성 226): GIN-size **0.4880** / MLP **0.6424** / LGBM **0.5664**\n • **Polygon** (n=172, 양성 11): 표본이 너무 적어 비교 추론 불가 (아카이브 테스트 Polygon 양성은 단 1개).",
        "**고정 경보 100개 검토 예산 (Top-100 Capture):**\n • **아카이브 테스트 (양성 107개 중):** 상위 1%(37개) GIN **20.8** vs MLP **23.0**; 경보 100개 GIN **49.2** vs MLP **51.0**.\n • **7일 테스트:** GIN-size·MLP **100.0개**, LGBM **99.0개** (단 양성 비율 56.16% 환경이므로 현장 성과와 다름).",
        "**교훈:** 통합 AP만 보지 말고 반드시 **체인별 표본 수와 AP**를 함께 읽어야 함."
    ], font_size=Pt(11.4))

    add_card(s15, Inches(6.83), Inches(2.05), Inches(5.7), Inches(4.75), "2. 확률 보정: 온도 스케일링 (Temperature Scaling)", TEAL)
    add_bullets_to_card(s15, Inches(6.98), Inches(2.65), Inches(5.4), Inches(4.0), [
        "**원리:** 테스트 레이블을 전혀 쓰지 않고, 검증 출력만으로 양의 스칼라 온도 **T** 한 개만 적합하여 **σ(logit(p)/T)**로 확률 신뢰도를 교정 (순위 불변 → AP 변화 없음).",
        "**아카이브 코호트 결과:** 모든 모델에서 보정 오차와 확률 손실 개선.\n • **가중 BCE GIN:** ECE **0.1374 → 0.0322**, NLL **0.2027 → 0.1019**\n • **Summary MLP:** ECE **0.0424 → 0.0186**, NLL **0.1016 → 0.0872**",
        "**7일 코호트 주의점:** GIN-size의 ECE는 **0.0975 → 0.0854**로 개선되었으나, LightGBM의 테스트 NLL은 **0.3039 → 0.3054**로 소폭 상승함.",
        "**시사점:** 보정이 보류 데이터의 확률 손실을 항상 낮추지는 않으므로, **순위 품질(AP)과 확률 품질(ECE/NLL)은 분리 보고**해야 함."
    ], font_size=Pt(11.4), bold_color=TEAL)

    add_footer(s15, 15)
    set_notes(s15,
        "실제 보안 운영 환경 관점에서 두 가지 추가 강건성 점검을 진행했습니다.\n\n"
        "첫째는 체인별 표본 수와 검토 예산입니다. 전체 데이터 통합 점수가 아무리 높아도 체인별로 뜯어보면 이야기가 달라집니다. "
        "7일 테스트에서 이더리움은 양성 1,800개에 AP가 0.97~0.98로 매우 높지만, BSC는 양성 226개에 GIN-size AP가 0.4880으로 뚝 떨어집니다. "
        "폴리곤은 테스트 양성이 7일에서 11개, 아카이브에서는 단 1개뿐이어서 통계적 비교 자체가 무의미합니다. 따라서 통합 지표 옆에 체인별 수치를 반드시 적어야 합니다.\n\n"
        "둘째는 확률 보정(Calibration)입니다. 모델이 내놓는 점수가 '실제 사기 확률'과 맞도록 검증 세트만을 써서 단일 온도 T로 스케일링했습니다. "
        "아카이브 GIN에서는 기대 보정 오차(ECE)가 0.1374에서 0.0322로 대폭 줄었지만, 7일 코호트의 LightGBM은 테스트 NLL이 0.3039에서 0.3054로 오히려 살짝 올라갔습니다. "
        "보정이 만능은 아니며, 순위 성능과 확률 보정 성능은 따로 보고해야 한다는 교훈을 얻었습니다.",
        {
            "온도 스케일링 (Temperature Scaling, TS)":
                "검증 데이터만으로 로짓을 나누는 단일 양수 파라미터 T를 찾아 모델의 과도한 확신(Overconfidence)을 완화하는 사후 보정법입니다. 단조 변환이므로 예측 순위(AP)는 변하지 않습니다.",
            "기대 보정 오차 (ECE, Expected Calibration Error)":
                "예측 확률을 15개 구간으로 나누었을 때 각 구간의 '평균 예측 확률'과 '실제 양성 비율' 사이의 차이를 가중 평균한 값으로, 0에 가까울수록 확률이 정확합니다.",
            "음의 로그 가능도 (NLL, Negative Log-Likelihood)":
                "예측한 확률이 실제 정답과 얼마나 잘 일치하는지 평가하는 확률 손실 지표로, 확률이 빗나갈수록 큰 패널티를 줍니다."
        }
    )

    # =========================================================================
    # SLIDE 16: 결과 4.6: 레이블 없는 그래프 이상 탐지기 (비지도 GAD)
    # =========================================================================
    s16 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s16)
    add_header(s16, "결과 4.6 (비지도 탐지기)", "레이블 없는 그래프 이상치 탐지기는 물려받은 레이블과 약하게만 일치한다", "점수 방향을 테스트 전에 고정하면, 그래프 오토인코더(DOMINANT)는 사기 토큰을 정상보다 훨씬 낮게 순위 매깁니다.")

    add_stat_card(s16, Inches(0.8), Inches(2.05), Inches(3.65), Inches(1.28), "ROC-AUC 0.1088", "아카이브 DOMINANT", "AP 0.0157 (무작위 0.0293 미만!)", CORAL, CORAL_LIGHT)
    add_stat_card(s16, Inches(4.84), Inches(2.05), Inches(3.65), Inches(1.28), "AP Lift +0.0670 / +0.0913", "CoLA (대조 학습)", "양 코호트 유일한 양의 AP 향상분", TEAL, TEAL_LIGHT)
    add_stat_card(s16, Inches(8.88), Inches(2.05), Inches(3.65), Inches(1.28), "ROC-AUC 0.2047", "아카이브 Isolation Forest", "전체 학습 비지도 기준선 (AP 0.0170)", AMBER, AMBER_LIGHT)

    add_card(s16, Inches(0.8), Inches(3.55), Inches(11.733), Inches(3.25), "비지도 그래프 이상 탐지(GAD) 대조군이 주는 두 번째 교훈", PRIMARY)
    add_bullets_to_card(s16, Inches(0.95), Inches(4.12), Inches(11.4), Inches(2.55), [
        "**DOMINANT (그래프 오토인코더)의 역방향 순위:** 평균 복원 오차가 클수록 비전형적 그래프로 점수화함. 결과 **아카이브 ROC-AUC 0.1088 (경보 100개 중 0.00개 포착)**, **7일 ROC-AUC 0.3173**. 결과를 본 뒤 점수 방향을 뒤집지 않고 원래 정의대로 정직하게 평가함.",
        "**왜 비전형성이 사기가 아닐까? (해석):** 검증하지 않은 한 가지 그럴듯한 해석은, 수명이 긴 정상 컨트랙트의 거대하고 복잡한 그래프가 오토인코더 입장에서는 복원하기 어렵고 더 비전형적으로 보이기 때문임.",
        "**CoLA vs OCGNN:** 국소 맥락과 대조하는 **CoLA**만 양 코호트에서 분명한 양의 AP 향상분(**+0.0670** 아카이브, **+0.0913** 7일, ROC-AUC 0.7078)을 달성함. 그러나 7일 상위 100개 경보에서는 **16.2개**만 포착해 무작위(56.16개) 미만이었음 (OCGNN 62.4개, DOMINANT 33.8개).",
        "**핵심 교훈:** 레이블 없이 학습하는 이상치 탐지기를 물려받은 범주로 채점하면, 모델이 생각하는 구조적 비전형성이 해당 데이터셋의 사기 정의와 얼마나 맞는지를 측정하는 셈이 됨 (GAD-in-the-Wild와 일치)."
    ], font_size=Pt(11.6))

    add_footer(s16, 16)
    set_notes(s16,
        "4.6절에서는 정답 레이블 없이 학습하는 대표적인 비지도 그래프 이상 탐지(GAD) 모델들을 테스트한 결과를 소개합니다.\n\n"
        "PyGOD의 DOMINANT, CoLA, OCGNN 그리고 Isolation Forest를 레이블 없이 학습시키고, 각 알고리즘이 원래 정의한 '이상 점수 방향' 그대로 평가했습니다.\n\n"
        "놀랍게도 그래프 오토인코더인 DOMINANT는 아카이브에서 ROC-AUC가 0.1088, 경보 100개 중 사기 포착 수가 0.00개였습니다! 0.5가 동전 던지기 무작위인데 그보다 훨씬 낮습니다. "
        "7일 코호트에서도 ROC-AUC 0.3173으로 역방향 순위를 매겼습니다. 왜 그럴까요? 오토인코더는 복잡하고 큰 그래프일수록 복원 오차가 커져서 이상치로 지목하기 쉬운데, "
        "블록체인에서는 수명이 긴 정상 컨트랙트가 사기 토큰보다 더 크고 다양한 그래프를 가지는 경우가 많기 때문입니다.\n\n"
        "국소 이웃 대조 학습을 쓰는 CoLA는 양 코호트 모두에서 양의 AP 향상분(+0.0670, +0.0913)을 냈지만, 정작 7일 코호트의 최상위 100개 경보 안에서는 16.2개만 잡아 무작위 기대치(56.16개)보다 적었습니다.\n\n"
        "즉, 비지도 탐지기가 찾는 '그래프 구조상의 특이점(Outlier)'과 보안 전문가가 라벨링한 '사기(Fraud)'는 서로 다를 수 있음을 명확히 보여줍니다.",
        {
            "비지도 그래프 이상 탐지 (Unsupervised GAD)":
                "사기/정상 정답 레이블 없이 그래프 자체의 연결 구조와 특징 분포만을 학습해, 정상 패턴에서 벗어난 대상을 이상치로 점수를 매기는 접근법입니다.",
            "그래프 오토인코더 (DOMINANT)":
                "입력 그래프의 인접 행렬과 노드 특징을 압축 후 복원하면서, 복원 오차가 큰 노드를 이상치로 탐지하는 대표적 비지도 모델입니다.",
            "ROC-AUC (수신자 조작 특성 곡선 아래 면적)":
                "무작위로 뽑은 양성 1개가 음성 1개보다 높은 점수를 받을 확률입니다. 0.5가 우연 수준이며, 0.1088처럼 0.5보다 훨씬 작다는 것은 양성이 오히려 하위권에 몰려 있음을 의미합니다."
        }
    )

    # =========================================================================
    # SLIDE 17: RQ3 기여: 평가 감사 체크리스트 & 의사결정 트리
    # =========================================================================
    s17 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s17)
    add_header(s17, "RQ3 기여: 평가 감사 프로토콜", "재사용 가능한 평가 체크리스트, 의사결정 트리 및 재현 패키지", "이 분야에서 보고된 점수를 독자가 올바르게 해석하려면 반드시 함께 제시해야 할 4가지 실무 체크리스트를 제안합니다.")

    add_fitted_picture(
        s17, "validity_decision_tree-1.png",
        Inches(0.8), Inches(2.0), Inches(5.8), Inches(4.85),
        caption="그림 7. 시간순 분할 및 그래프 크기 편향 점검을 위한 의사결정 트리"
    )

    add_card(s17, Inches(6.83), Inches(2.0), Inches(5.7), Inches(4.85), "실무자를 위한 4단계 평가 감사 체크리스트 (RQ3)", TEAL)
    add_bullets_to_card(s17, Inches(6.98), Inches(2.58), Inches(5.4), Inches(4.15), [
        "**① 시점 분리 기록 (Timestamp Hygiene):**\n 표본 시각(정렬 기준), 전송 cutoff(**tᵢ**), 레이블이 확보된 시각을 별도 필드로 명확히 기록하고 미래 전송 누출 여부를 검증할 것.",
        "**② 정렬 민감도 및 고정 창 구축 (5%p 규칙):**\n 정렬 시점 변화에 따른 양성 비율 전이를 진단하고, 차이가 크면 유한 관측 창 코호트(예: 7일)를 분리 구축하며 둘을 짝지은 비교로 섞지 말 것.",
        "**③ 크기 접근성 & 단순 대조군 의무화:**\n GNN 판독(Readout)이 그래프 크기를 직접 받는지 확인하고, 동일 학습·조율 예산으로 **개수 기반(Count-only) 및 요약 특징 대조군**을 반드시 함께 보고할 것.",
        "**④ 다각적 보고 & 공개 감사 패키지:**\n AP/AP lift 옆에 클래스·체인별 표본 수, 고정 검토 예산(Top-k), 검증 기반 보정 지표(ECE/NLL)를 따로 보고. 본 연구의 CLI 감사 도구 및 `replay.py` 패키지 공개."
    ], font_size=Pt(11.3), space_after=Pt(5), bold_color=TEAL)

    add_footer(s17, 17)
    set_notes(s17,
        "지금까지 발견한 함정들을 바탕으로, RQ3에서는 다른 연구자나 실무자들이 그대로 따라 쓸 수 있는 '평가 감사 체크리스트'와 '의사결정 트리'를 제안합니다.\n\n"
        "왼쪽 그림 7의 의사결정 트리는 데이터를 처음 받아서 모델을 평가할 때 어떤 순서로 무엇을 확인해야 하는지를 단계별로 안내합니다.\n\n"
        "오른쪽의 4가지 핵심 권고 사항은 다음과 같습니다:\n"
        "첫째, 데이터를 정렬한 시점, 모델이 보는 cutoff 시점, 그리고 사기 레이블이 확보된 시점을 반드시 분리해서 기록해야 합니다.\n"
        "둘째, 첫 거래와 마지막 거래로 정렬했을 때 양성 비율이 달라지면, 아카이브 전체가 아니라 관측 기간을 똑같이 자른 코호트를 따로 만들어야 합니다.\n"
        "셋째, GNN 모델을 평가할 때는 판독(Readout) 단계가 노드·에지 크기를 반영하는지 점검하고, 반드시 노드/에지 개수만 쓰는 단순 대조군과 MLP를 같은 예산으로 비교해 보고해야 합니다.\n"
        "넷째, 통합 AP 하나만 내세우지 말고 체인별 표본 수, 실무 검토 예산 포착 수, 확률 보정 오차를 함께 보고해야 합니다. 저희는 이 전 과정을 검증하는 CLI 감사 도구와 167개 점수 배열을 재현하는 패키지도 공개합니다.",
        {
            "평가 감사 체크리스트 (Evaluation Audit Checklist)":
                "모델 학습 전에 데이터 누출과 편향을 막고, 모델 평가 후에 단순 대조군 대비 실질적 우위를 입증했는지 확인하는 7개 항목의 표준 점검표(Supplement 수록)입니다.",
            "수치 재현 패키지 (replay.py & check_diagnostics.py)":
                "전체 2.68억 행 원천 데이터를 다시 학습하지 않더라도, 보존된 모델 점수 배열과 통제 진단을 실행해 논문의 표와 통계 검정 수치를 그대로 재현할 수 있게 만든 공개 검증 패키지입니다.",
            "CLI 감사용 명령줄 도구":
                "정렬 키 변경에 따른 양성 비율 변화, cutoff 준수 여부, 개수 기준선 AP를 자동으로 계산해 주는 명령줄 검증 도구입니다."
        }
    )

    # =========================================================================
    # SLIDE 18: 한계점 (Limitations)
    # =========================================================================
    s18 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s18)
    add_header(s18, "연구의 한계점", "결과의 해석 범위를 분명히 하기 위한 4가지 한계 (Limitations)", "이 연구는 단일 아카이브의 사후 레이블 데이터에서 도출되었으며, R325에서는 사전·사후 구분까지 투명하게 명시했습니다.")

    add_card(s18, Inches(0.8), Inches(2.05), Inches(5.7), Inches(2.3), "1. 단일 아카이브(GoG) 기반의 일반화 한계", PRIMARY)
    add_bullets_to_card(s18, Inches(0.95), Inches(2.58), Inches(5.4), Inches(1.65), [
        "모든 실험 결과는 단일 GoG 아카이브(24,316개)에서 도출됨. 7일 코호트는 같은 모집단을 다시 자른 것이지 새로운 데이터의 독립 재현이 아님.",
        "정렬 효과와 크기 효과가 일반화되려면 타임스탬프가 포함된 **두 번째 독립 데이터셋** 검증이 추가로 필요함."
    ], font_size=Pt(11.4))

    add_card(s18, Inches(6.83), Inches(2.05), Inches(5.7), Inches(2.3), "2. 사후 레이블과 '조기 경보' 주장의 한계", CORAL)
    add_bullets_to_card(s18, Inches(6.98), Inches(2.58), Inches(5.4), Inches(1.65), [
        "물려받은 레이블에는 **사기 발견 또는 확정 시각이 없음**. 따라서 아카이브 입력과 7일 입력 모두에 이미 사기 발생 이후 활동이 섞여 있을 수 있음.",
        "따라서 본 연구 결과는 미래의 실시간 조기 경보(Early Warning) 능력을 보장하지 않으며, 관측 수명은 경제적 수명과 다름."
    ], font_size=Pt(11.4), bold_color=CORAL)

    add_card(s18, Inches(0.8), Inches(4.55), Inches(5.7), Inches(2.3), "3. 표본 기간 제약과 지갑·행위자 의존성", AMBER)
    add_bullets_to_card(s18, Inches(0.95), Inches(5.08), Inches(5.4), Inches(1.65), [
        "아카이브 테스트는 약 19시간(양성 107개, Polygon 1개)에 불과하고 7일 코호트와 양성 비율이 크게 달라, 장기 이전 가능성(transportability)을 보장 못함.",
        "컨트랙트 주소가 겹치지 않아도 동일 배포자나 거래 상대방을 공유할 수 있음(거래 상대방 군집 부트스트랩을 보완 제시하나 배포자 독립성은 미해결)."
    ], font_size=Pt(11.4), bold_color=AMBER)

    add_card(s18, Inches(6.83), Inches(4.55), Inches(5.7), Inches(2.3), "4. 사전·사후 구분 투명성 (R325 정직성 표시)", PURPLE)
    add_bullets_to_card(s18, Inches(6.98), Inches(5.08), Inches(5.4), Inches(1.65), [
        "크기 비교(H2)는 첫 7일 패널에서 약한 GIN을 관측한 **뒤에** 계획되었으며, 아카이브 이득이 작은 이유와 GIN-0 실패 설명은 **사후 선형 탐침**에서 나온 해석임.",
        "시간 GATv2와 순환 GRU 비교 모델은 제한된 구현이며 TGAT·TGN 같은 동적 GNN 일반의 성능 한계를 정하지 않음."
    ], font_size=Pt(11.4), bold_color=PURPLE)

    add_footer(s18, 18)
    set_notes(s18,
        "과학적 엄밀성과 정직성을 지키기 위해 논문 6절 한계(Limitations)에서 분명히 선을 긋고 있는 4가지 사항을 말씀드리겠습니다.\n\n"
        "첫째, 모든 결과는 GoG라는 단일 아카이브에서 나왔습니다. 7일 코호트 역시 같은 데이터를 다른 기준으로 다시 자른 것이지 별도 수집한 새 데이터셋이 아니므로, 다른 데이터셋에서도 일반화되는지는 추가 확인이 필요합니다.\n\n"
        "둘째, 원천 데이터에 사기가 '언제 적발되었는지' 시각이 적혀 있지 않습니다. 그래서 초기 7일 거래 안에 이미 사기꾼이 돈을 빼낸 이후의 거래가 포함되어 있을 수 있으므로, '이 모델이 사기가 터지기 전에 미리 막아준다'고 과장해서 해석하면 안 됩니다.\n\n"
        "셋째, 아카이브 테스트 구간이 하루도 안 되고 폴리곤 양성이 1개뿐이며, 서로 다른 컨트랙트라도 같은 사기꾼 지갑이 여러 개를 배포했을 가능성이 있어 완전히 독립적인 표본이라 보기 어렵습니다.\n\n"
        "넷째, R325에서 특히 투명하게 밝힌 부분으로, 그래프 크기 비교는 7일 코호트 초기 결과에서 GIN이 약한 것을 보고 나서 계획한 분석이며 선형 탐침 역시 사후 진단이라는 점을 명백히 기록했습니다.",
        {
            "사후 범주 레이블 (Post-hoc Label)":
                "사건이 발생한 뒤 나중에 사기 여부가 판정되어 기록된 레이블로, 실제 범죄 착수 시각이나 피해 인지 시각 정보가 누락된 상태를 말합니다.",
            "이전 가능성 (Transportability)":
                "한 시점이나 한 환경에서 학습·검증된 모델의 성능이 미래의 다른 배포 시점이나 다른 환경에서도 동일하게 유지되는 성질입니다.",
            "거래 상대방 군집 부트스트랩 (Counterparty Cluster Bootstrap)":
                "가장 빈번하게 거래한 상대방 지갑을 공유하는 컨트랙트들을 하나의 군집으로 묶어 재표집함으로써, 지갑 공유로 인한 통계적 의존성을 보수적으로 점검하는 기법입니다."
        }
    )

    # =========================================================================
    # SLIDE 19: 결론 및 세미나 토론
    # =========================================================================
    s19 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s19)
    add_header(s19, "결론 및 세미나 토론", "마무리: 모델 아키텍처보다 먼저 물어야 할 두 가지 질문", "블록체인 GNN 평가에서 관측 시점 고정과 그래프 크기 통제는 선택이 아니라 출발점입니다.")

    add_card(s19, Inches(0.8), Inches(2.05), Inches(5.7), Inches(4.75), "1. R325 결론 핵심 요약 (4대 메시지)", PRIMARY)
    add_bullets_to_card(s19, Inches(0.95), Inches(2.65), Inches(5.4), Inches(4.0), [
        "**① 관측 시점을 고정하라:** 마지막 전송 vs 첫 전송 정렬만으로 테스트 양성 비율이 **2.93% → 56.99%**로 바뀜. 모든 컨트랙트를 동일 기간 관측하는 7일 코호트(**56.16%**)로 정렬 편향을 드러냄.",
        "**② 그래프 크기를 통제하라:** 평균–최대 GIN-0은 7일 코호트에서 **0.6418**에 그치나 노드·에지 개수를 더하면 **0.9445**로 회복되며, 아카이브에서는 개수 4개 LR(**0.4438**)이 GIN(**0.4524**)에 필적함.",
        "**③ 두 조건은 함께 보고되어야 한다:** 관측 창에 따라 어느 쪽 이력이 더 큰지 방향이 바뀌므로, 고정 창 없이는 크기 효과를, 크기 통제 없이는 관측 창 효과를 읽을 수 없음.",
        "**④ 비지도 괴리 & 감사 표준:** 비지도 탐지기는 레이블과 약하게 일치함(DOMINANT ROC-AUC **0.1088**). 시점·cutoff·표본 수·단순 개수 대조군을 포함한 평가 감사를 권고함."
    ], font_size=Pt(11.6))

    add_card(s19, Inches(6.83), Inches(2.05), Inches(5.7), Inches(4.75), "2. 랩 세미나 토론 주제 (함께 생각해 볼 질문)", TEAL)
    add_bullets_to_card(s19, Inches(6.98), Inches(2.65), Inches(5.4), Inches(4.0), [
        "**토론 1 [내 연구의 데이터 분할 점검]:**\n 우리가 다루는 시계열·그래프 데이터셋에서도, 개체의 수명이나 수집 종료 시점 때문에 의도치 않은 **생존자 편향**이나 **양성 비율 전이**가 숨어 있지는 않은가?",
        "**토론 2 [단순 기준선(Baseline)의 힘]:**\n 복잡한 딥러닝 아키텍처를 제안하기 전에, **노드/에지 개수 1~4개나 요약 통계량 기반의 단순한 선형·트리 모델**과 먼저 비교해 보았는가?",
        "**토론 3 [블록체인·보안 실무 확장]:**\n 사기 발견 시각 메타데이터가 확보되고 배포자 지갑 의존성까지 통제된 데이터셋이 구축된다면, GNN의 순수 위상 학습이 언제 진정한 이점을 발휘할 수 있을까?"
    ], font_size=Pt(11.8), space_after=Pt(10), bold_color=TEAL)

    add_footer(s19, 19)
    set_notes(s19,
        "마지막 슬라이드입니다. 오늘 TDS R325 논문 발표를 네 줄의 핵심 메시지로 정리해 보겠습니다.\n\n"
        "첫째, 관측 시점을 고정해야 합니다. 아카이브를 어떤 시점으로 자르느냐만으로 테스트 사기 비율이 2.93%에서 56.99%로 달라지기 때문입니다.\n"
        "둘째, 그래프 크기를 통제해야 합니다. 평균·최대 풀링을 쓰는 GNN이 못하거나 잘하는 이유의 상당 부분은 그래프의 노드와 에지 개수에 있었습니다.\n"
        "셋째, 관측 창에 따라 어느 클래스의 그래프가 더 큰지 방향까지 달라지므로 이 두 요건은 반드시 함께 보고해야 합니다.\n"
        "넷째, 레이블 없는 이상 탐지기는 물려받은 사기 레이블과 약하게만 일치하므로, 시점 기록과 단순 개수 대조군을 포함한 감사 절차가 필수적입니다.\n\n"
        "오른쪽에 적은 세 가지 질문은 우리 연구실의 다른 주제들에도 똑같이 적용해 볼 수 있는 생각거리입니다. "
        "각자 진행하시는 연구에서도 복잡한 모델을 올리기 전에 데이터 분할의 시간 기준과 가장 단순한 기준선부터 점검해 보시는 계기가 되었으면 합니다. "
        "발표를 들어주셔서 감사합니다. 궁금하신 점이나 논의할 부분을 자유롭게 말씀해 주세요.",
        {
            "기준선 대조 (Baseline Comparison)":
                "제안하는 고도화된 모델의 성능 향상이 실제 모델 구조의 우수함 때문인지 확인하기 위해, 가장 단순한 통계량이나 선형 모델을 먼저 검증하는 과학적 연구 원칙입니다.",
            "과제 정의의 일부로서의 분할 (Split as Problem Definition)":
                "데이터 분할 방식은 단순한 공학적 전처리가 아니라 '모델이 현실에서 어떤 대상을 어떤 정보만으로 예측하는가'라는 문제 자체를 결정한다는 의미입니다."
        }
    )

    prs.save(OUTPUT_PPTX)
    print(f"Saved R325 presentation to: {OUTPUT_PPTX}")
    print(f"Slide count: {len(prs.slides)}")


if __name__ == "__main__":
    build_all_slides()
