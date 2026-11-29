#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Lab Meeting Presentation PPTX for TDS R324 Paper.
Audience: Master's students (cybersecurity / graph ML beginner-friendly).
Constraints: <= 20 slides, 16:9 widescreen, rich speaker notes with technical term glossaries.
"""

import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor

# Color Palette (Modern, Academic, Clean)
BG_COLOR = RGBColor(248, 250, 252)          # Slate 50
TEXT_DARK = RGBColor(15, 23, 42)            # Slate 900
TEXT_MUTED = RGBColor(71, 85, 105)          # Slate 600
TEXT_LIGHT = RGBColor(148, 163, 184)        # Slate 400

PRIMARY = RGBColor(30, 58, 138)             # Deep Navy (Blue 900)
PRIMARY_ACCENT = RGBColor(37, 99, 235)      # Blue 600
PRIMARY_LIGHT = RGBColor(239, 246, 255)     # Blue 50

TEAL = RGBColor(13, 148, 136)               # Teal 600
TEAL_LIGHT = RGBColor(240, 253, 250)        # Teal 50

CORAL = RGBColor(225, 29, 72)               # Rose 600
CORAL_LIGHT = RGBColor(255, 241, 242)       # Rose 50

AMBER = RGBColor(217, 119, 6)               # Amber 600
AMBER_LIGHT = RGBColor(254, 243, 199)       # Amber 50

PURPLE = RGBColor(126, 34, 206)             # Purple 700
PURPLE_LIGHT = RGBColor(250, 245, 255)      # Purple 50

CARD_BG = RGBColor(255, 255, 255)           # Pure White
CARD_BORDER = RGBColor(226, 232, 240)       # Slate 200

FONT_NAME = "Malgun Gothic"

FIGURES_DIR = "/mnt/d/_Work/goat_bank/dlg_gnn/projects/tds/papers/submission_324/slides_figures"
OUTPUT_PPTX = "/mnt/d/_Work/goat_bank/dlg_gnn/projects/tds/papers/submission_324/TDS_R324_Lab_Meeting.pptx"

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

def add_header(slide, category, title, subtitle=None):
    # Category Pill
    pill = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.5), Inches(2.2), Inches(0.36)
    )
    pill.fill.solid()
    pill.fill.fore_color.rgb = PRIMARY_LIGHT
    pill.line.color.rgb = PRIMARY_ACCENT
    pill.line.width = Pt(1)
    tf_p = pill.text_frame
    tf_p.word_wrap = True
    tf_p.margin_left = Inches(0.1)
    tf_p.margin_top = Inches(0.04)
    p = tf_p.paragraphs[0]
    p.text = category
    p.font.name = FONT_NAME
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_ACCENT
    p.alignment = PP_ALIGN.CENTER

    # Title & Subtitle Box
    txBox = slide.shapes.add_textbox(Inches(0.8), Inches(0.95), Inches(11.733), Inches(1.1))
    tf = txBox.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0

    p_title = tf.paragraphs[0]
    p_title.text = title
    p_title.font.name = FONT_NAME
    p_title.font.size = Pt(22)
    p_title.font.bold = True
    p_title.font.color.rgb = TEXT_DARK

    if subtitle:
        p_sub = tf.add_paragraph()
        p_sub.text = subtitle
        p_sub.font.name = FONT_NAME
        p_sub.font.size = Pt(13)
        p_sub.font.color.rgb = TEXT_MUTED
        p_sub.space_before = Pt(4)

def add_card(slide, left, top, width, height, title=None, title_color=PRIMARY, bg_color=CARD_BG, border_color=CARD_BORDER):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1)

    if title:
        tb = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), width - Inches(0.4), Inches(0.5))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_top = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_NAME
        p.font.size = Pt(15)
        p.font.bold = True
        p.font.color.rgb = title_color
    return card

def add_bullets_to_card(slide, left, top, width, height, items, font_size=Pt(12.5), space_after=Pt(8)):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.1)
    tf.margin_top = Inches(0.1)
    tf.margin_right = Inches(0.1)

    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = space_after
        p.font.name = FONT_NAME

        # Support prefix bold if formatted as "PREFIX: REST" or "**PREFIX** REST"
        if ": " in item:
            prefix, rest = item.split(": ", 1)
            run1 = p.add_run()
            run1.text = "• " + prefix + ": "
            run1.font.bold = True
            run1.font.size = font_size
            run1.font.color.rgb = TEXT_DARK

            run2 = p.add_run()
            run2.text = rest
            run2.font.bold = False
            run2.font.size = font_size
            run2.font.color.rgb = TEXT_DARK
        else:
            run = p.add_run()
            run.text = "• " + item
            run.font.size = font_size
            run.font.color.rgb = TEXT_DARK

def add_stat_card(slide, left, top, width, height, value, label, sublabel=None, accent_color=PRIMARY_ACCENT, bg_color=CARD_BG):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    tb = slide.shapes.add_textbox(left + Inches(0.15), top + Inches(0.12), width - Inches(0.3), height - Inches(0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0

    p_val = tf.paragraphs[0]
    p_val.text = value
    p_val.font.name = FONT_NAME
    p_val.font.size = Pt(26)
    p_val.font.bold = True
    p_val.font.color.rgb = accent_color
    p_val.alignment = PP_ALIGN.CENTER

    p_lbl = tf.add_paragraph()
    p_lbl.text = label
    p_lbl.font.name = FONT_NAME
    p_lbl.font.size = Pt(12)
    p_lbl.font.bold = True
    p_lbl.font.color.rgb = TEXT_DARK
    p_lbl.alignment = PP_ALIGN.CENTER
    p_lbl.space_before = Pt(2)

    if sublabel:
        p_sub = tf.add_paragraph()
        p_sub.text = sublabel
        p_sub.font.name = FONT_NAME
        p_sub.font.size = Pt(10.5)
        p_sub.font.color.rgb = TEXT_MUTED
        p_sub.alignment = PP_ALIGN.CENTER
        p_sub.space_before = Pt(2)

def set_notes(slide, script_text, glossary_dict=None):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    content = "======================================================================\n"
    content += "【발표 대본 및 진행 가이드 (Speaker Script)】\n"
    content += "----------------------------------------------------------------------\n"
    content += script_text.strip() + "\n\n"

    if glossary_dict:
        content += "======================================================================\n"
        content += "【석사과정 눈높이 핵심 용어 해설 (Terminology & Background Glossary)】\n"
        content += "----------------------------------------------------------------------\n"
        for term, desc in glossary_dict.items():
            content += f"■ {term}:\n  {desc}\n\n"
        content += "======================================================================\n"

    tf.text = content

def build_all_slides():
    prs = create_presentation()

    # -------------------------------------------------------------
    # SLIDE 1: 표지
    # -------------------------------------------------------------
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s1)

    # Accent decorative bar
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.5), Inches(0.2), Inches(4.2))
    bar.fill.solid()
    bar.fill.fore_color.rgb = PRIMARY_ACCENT
    bar.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(1.2), Inches(1.5), Inches(11.0), Inches(4.2))
    tf1 = tb1.text_frame
    tf1.word_wrap = True

    p0 = tf1.paragraphs[0]
    p0.text = "TDS R324 랩 세미나 | 블록체인 이상 탐지 연구"
    p0.font.name = FONT_NAME
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = PRIMARY_ACCENT
    p0.space_after = Pt(12)

    p1 = tf1.add_paragraph()
    p1.text = "블록체인 사기 탐지에서 데이터 분할 시점과\n그래프 크기가 미치는 영향"
    p1.font.name = FONT_NAME
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = TEXT_DARK
    p1.space_after = Pt(16)

    p2 = tf1.add_paragraph()
    p2.text = "Auditing Sampling-Associated Prevalence Shift in Supervised Blockchain Graph Anomaly Screening"
    p2.font.name = FONT_NAME
    p2.font.size = Pt(15)
    p2.font.bold = False
    p2.font.color.rgb = TEXT_MUTED
    p2.space_after = Pt(28)

    p3 = tf1.add_paragraph()
    p3.text = "발표 일시: 2026년 11월 랩미팅 | 발표 대상: 연구실 연구원 (석사과정 눈높이 세미나)"
    p3.font.name = FONT_NAME
    p3.font.size = Pt(12)
    p3.font.color.rgb = PRIMARY

    set_notes(s1,
        "안녕하세요. 오늘 랩미팅에서는 우리 연구실에서 진행해 온 블록체인 트랜잭션 네트워크 기반 사기 탐지 연구, "
        "TDS R324 논문의 핵심 내용과 발견점을 소개해 드리고자 합니다.\n\n"
        "오늘 발표의 핵심 테이크어웨이를 먼저 한 문장으로 요약하자면 다음과 같습니다:\n"
        "'우리가 그동안 복잡한 그래프 신경망(GNN)의 성능이라고 믿어왔던 우수한 수치들이, 실은 데이터를 자르는 시점(Timestamp)의 착시와 "
        "단순한 노드·에지 개수(Graph Size)만으로도 상당 부분 재현될 수 있다'는 점입니다.\n\n"
        "우리 랩원분들께서 블록체인이나 금융 사기 탐지 분야에 아직 익숙하지 않으실 수 있기 때문에, "
        "수식보다는 직관적인 개념과 실제 데이터 현상 위주로 차근차근 쉽게 설명드리겠습니다.",
        {
            "블록체인 사기 탐지(Blockchain Fraud Detection)":
                "이더리움, BSC 등 공개 블록체인 상에서 발행된 수많은 스마트 컨트랙트(토큰) 중, 투자자를 속여 자금을 탈취하는 스캠·러그풀·폰지 사기 등을 기계학습으로 자동 선별(Screening)하는 사이버 보안 분야입니다.",
            "그래프 신경망(GNN)":
                "데이터를 점(노드: 지갑 주소)과 선(에지: 코인 전송)으로 연결된 네트워크 구조로 표현하고, 이웃 노드 간 정보를 주고받는 '메시지 패싱'을 통해 패턴을 학습하는 딥러닝 모델입니다.",
            "양성 비율 전이(Prevalence Shift)":
                "데이터셋을 학습·검증·테스트 세트로 나눌 때, 각 세트 안에 포함된 실제 사기(양성)의 비율이 극단적으로 달라지는 현상을 의미합니다. 이 비율이 바뀌면 정확도 지표가 왜곡됩니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 2: 연구 배경 - 왜 스마트 컨트랙트 사기 탐지인가?
    # -------------------------------------------------------------
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s2)
    add_header(s2, "연구 배경", "탈중앙화 금융(DeFi)의 급성장과 스마트 컨트랙트 사기 범죄", "하루 수천 개의 신규 토큰 배포... 수동 전수 조사는 불가능하여 자동화된 ML 스크리닝이 필수적입니다.")

    add_card(s2, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "1. 스마트 컨트랙트와 사기 위협", PRIMARY)
    add_bullets_to_card(s2, Inches(0.9), Inches(2.8), Inches(5.4), Inches(3.9), [
        "스마트 컨트랙트 보편화: 이더리움(Ethereum), BSC, Polygon 등에서 누구나 코드로 자산을 정의하고 발행 가능 (ERC-20 토큰).",
        "사이버 금융 사기의 범람: 탈중앙화 환경에서는 중앙 관리자나 사전 심사가 없어 악성 행위자가 손쉽게 사기 토큰을 배포.",
        "수동 검토의 한계: 매일 수천 개의 신규 컨트랙트가 등록되므로 거래소나 보안 분석가가 일일이 코드를 열어보고 심사할 수 없음.",
        "목표: 위험한 컨트랙트를 우선순위화하여 보안 감사팀에 넘기는 **조기 스크리닝(Screening) 머신러닝 모델** 개발."
    ])

    add_card(s2, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "2. 주요 사기 유형 (Positive Labels)", CORAL)
    add_bullets_to_card(s2, Inches(6.9), Inches(2.8), Inches(5.5), Inches(3.9), [
        "러그풀 (Rug Pull): 토큰을 발행하고 탈중앙화 거래소(DEX)에 유동성을 공급한 뒤, 투자자들의 자금이 모이면 유동성을 한 번에 회수하여 잠적하는 '먹튀' 수법.",
        "스캠 토큰 (Scam Token): 유명 프로젝트나 코인을 사칭하거나, 매수는 가능하지만 매도는 불가능하게 코드를 조작(Honeypot)하여 투자금을 가로채는 행위.",
        "스마트 폰지 (Smart Ponzi): 신규 투자자가 입금한 자금으로 기존 투자자에게 고수익 배당을 지급하다가 유입이 줄어들면 붕괴하는 다단계 금융사기.",
        "공통적 행동 특성: 자금을 탈취한 직후 지갑을 버리기 때문에 **극단적으로 짧은 생애주기(수명)**를 가짐."
    ])

    set_notes(s2,
        "먼저 왜 블록체인에서 사기 컨트랙트를 탐지해야 하는지 배경을 말씀드리겠습니다.\n\n"
        "이더리움이나 바이낸스 스마트 체인(BSC)과 같은 현대 블록체인에서는 누구나 몇 줄의 코드로 자신만의 암호화폐(토큰)를 발행할 수 있습니다. "
        "하지만 문제는 은행이나 증권거래소와 달리, 블록체인에는 사전 심사나 중앙 감독 기구가 없다는 점입니다.\n\n"
        "이로 인해 사기꾼들이 '러그풀(Rug pull)'이라 불리는 유동성 회수 먹튀, 매도가 안 되는 악성 코드인 '허니팟(Honeypot)', "
        "혹은 다단계 폰지 사기를 목적으로 가짜 토큰을 대량 배포하고 있습니다. 피해 규모는 매년 수조 원에 달합니다.\n\n"
        "하루에도 수천 개씩 쏟아지는 토큰을 사람이 일일이 소스코드를 열어 검사할 수는 없기 때문에, "
        "트랜잭션(거래) 데이터를 기반으로 사기 의심 토큰을 상위권에 정렬해 주는 '머신러닝 기반 스크리닝(Screening)' 시스템이 절대적으로 필요합니다.",
        {
            "스마트 컨트랙트(Smart Contract)":
                "블록체인 상에 배포되어 특정 조건이 충족되면 자동으로 실행되는 프로그램 코드입니다. 누구나 이 코드를 이용해 자신만의 암호화폐(토큰)를 만들 수 있습니다.",
            "러그풀(Rug Pull)":
                "양탄자(Rug)를 갑자기 잡아당겨(Pull) 위에 서 있던 사람들을 넘어뜨린다는 뜻으로, 암호화폐 개발자가 유치한 투자금을 일시에 전액 인출하여 도주하는 대표적인 블록체인 먹튀 수법입니다.",
            "스크리닝(Screening)":
                "수많은 대상 중에서 정밀 조사가 필요한 의심 대상을 머신러닝 점수를 이용해 걸러내고 우선순위를 매기는 선별 절차입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 3: 기존 GNN 접근법과 의문점
    # -------------------------------------------------------------
    s3 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s3)
    add_header(s3, "관련 연구", "그래프 신경망(GNN) 기반 사기 탐지와 기존 연구들의 접근법", "자금 이동을 네트워크로 모델링하여 높은 성능을 보고하지만, 벤치마크 환경의 건전성 검증은 부족했습니다.")

    add_card(s3, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "1. 왜 그래프(Graph)로 표현하는가?", PRIMARY)
    add_bullets_to_card(s3, Inches(0.9), Inches(2.8), Inches(5.4), Inches(3.9), [
        "자금 흐름의 네트워크 본질: 지갑 주소는 노드(Node), 토큰의 송수신 거래는 방향성 에지(Directed Edge)로 완벽히 대응.",
        "부분 그래프(Subgraph) 단위 분석: 하나의 토큰 컨트랙트에서 발생한 모든 트랜잭션이 모여 하나의 독자적 그래프 $G_i = (V_i, E_i)$를 형성.",
        "이웃 상호작용 학습: 자금 세탁용 다단계 지갑, 중간 경유지, 자금 집결지 등 복잡한 토폴로지 패턴이 그래프 구조 안에 내포됨.",
        "GNN의 부상: GIN(Graph Isomorphism Network), GAT, GraphSAGE 등이 컨트랙트 사기 탐지 연구에 표준으로 자리 잡음."
    ])

    add_card(s3, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "2. 기존 벤치마크의 주장과 미지의 의문", PURPLE)
    add_bullets_to_card(s3, Inches(6.9), Inches(2.8), Inches(5.5), Inches(3.9), [
        "기존 학계의 지배적 결론: 'GNN이 표 형식 모델(MLP, LightGBM, Random Forest)보다 구조 학습 능력 덕분에 압도적으로 우수하다!'",
        "보고된 화려한 수치: 다중 체인 벤치마크(GoG 등)에서 GNN 계열이 Average Precision(AP) 0.85~0.95 이상의 높은 성능을 보고.",
        "우리가 던진 본질적 의문: \n 1) 그 성능이 정말 '복잡한 이웃 메시지 패싱' 덕분인가?\n 2) 벤치마크 데이터를 나눈 방식(Train/Test Split)에 현실적인 문제는 없는가?\n 3) 혹시 모델이 위상이 아니라 '단순한 크기(Size)'만 외운 것은 아닌가?"
    ])

    set_notes(s3,
        "자, 그렇다면 왜 연구자들은 이 문제를 풀기 위해 그래프 신경망(GNN)을 쓸까요?\n\n"
        "토큰 거래 데이터를 생각해보면 아주 자연스럽습니다. A라는 사람이 B에게 코인을 전송하면, A와 B는 점(Node)이 되고 거래는 선(Edge)이 됩니다. "
        "하나의 토큰 컨트랙트 안에서 일어난 수천 수만 건의 거래가 모이면 하나의 거대한 '자금 흐름 네트워크(그래프)'가 완성됩니다.\n\n"
        "GNN은 내 이웃 지갑들이 누구인지, 돈이 어디로 흘러가는지를 단계별로 요약하는 '메시지 패싱' 알고리즘을 사용합니다. "
        "그래서 최근 여러 탑티어 학회 논문들에서는 'GNN이 기존 머신러닝보다 월등히 뛰어나다'며 90%가 넘는 높은 정밀도를 자랑해 왔습니다.\n\n"
        "하지만 저희는 한 걸음 물러서서 근본적인 질문을 던졌습니다. "
        "'저 화려한 성능이 정말 GNN의 뛰어난 그래프 위상 이해력 덕분일까? 아니면 평가 데이터셋이 만들어진 방식이나 다른 숨겨진 요인 때문은 아닐까?' 하는 점입니다.",
        {
            "그래프(Graph)와 부분 그래프(Subgraph)":
                "점(노드: 지갑 주소)과 선(에지: 거래 내역)으로 이루어진 데이터 구조입니다. 이 논문에서는 하나의 토큰 컨트랙트에서 일어난 거래들의 모임을 하나의 독립적인 부분 그래프로 취급합니다.",
            "메시지 패싱(Message Passing)":
                "GNN의 핵심 원리로, 연결된 이웃 노드들의 특징(Feature) 벡터를 모아서(Aggregate) 자신의 상태를 갱신(Update)하는 반복 연산입니다.",
            "GIN (Graph Isomorphism Network)":
                "그래프가 서로 같은 구조인지 판별하는 Weisfeiler-Lehman(1-WL) 테스트만큼 강력한 표현력을 갖도록 설계된 대표적인 최신 GNN 아키텍처입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 4: 핵심 문제의식 - 시간순 분할(Temporal Split)의 함정
    # -------------------------------------------------------------
    s4 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s4)
    add_header(s4, "문제 제기", "평가 데이터 분할의 치명적 맹점: 컨트랙트의 '시간'은 언제인가?", "미래 정보 누출을 막기 위한 시간순 분할이, 오히려 극심한 표본 선택 편향을 낳는 역설이 발생합니다.")

    add_stat_card(s4, Inches(0.8), Inches(2.2), Inches(3.6), Inches(1.3), "Temporal Split", "시계열 머신러닝의 상식", "미래 데이터 누출(Data Leakage) 방지", PRIMARY_ACCENT, PRIMARY_LIGHT)
    add_stat_card(s4, Inches(4.8), Inches(2.2), Inches(3.6), Inches(1.3), "Lifetime (수명)", "컨트랙트는 점(Point)이 아님", "첫 거래(f_i)부터 마지막 거래(l_i)까지 지속", AMBER, AMBER_LIGHT)
    add_stat_card(s4, Inches(8.8), Inches(2.2), Inches(3.7), Inches(1.3), "Cutoff 정렬 함정", "어느 시점으로 정렬할 것인가?", "마지막 거래 정렬 시 아카이브 생존자만 선발", CORAL, CORAL_LIGHT)

    add_card(s4, Inches(0.8), Inches(3.7), Inches(11.733), Inches(3.2), "시계열 정렬 기준의 딜레마와 기존 벤치마크의 오류", TEXT_DARK)
    add_bullets_to_card(s4, Inches(1.0), Inches(4.3), Inches(11.3), Inches(2.4), [
        "머신러닝 평가의 대원칙: 과거 데이터로 학습(Train)하고 미래 데이터로 테스트(Test)해야 실제 배포 시 성능을 올바르게 측정할 수 있음.",
        "블록체인 컨트랙트의 독특한 특성: 이미지나 텍스트와 달리, 컨트랙트는 첫 거래($f_i$)부터 마지막 거래($l_i$)까지 수개월~수년간 활동하는 '수명(Observed Lifetime)'을 가짐.",
        "기존 공개 벤치마크(GoG)의 편리한 선택: 아카이브를 구축할 때 컨트랙트의 **'마지막 전송 시각($l_i$)'**을 기준으로 시간순 정렬하여 70/15/15로 분할함.",
        "발생한 치명적 부작용: 마지막 거래로 정렬하면, 테스트 세트(가장 최신 15%)에는 '아카이브 수집이 끝나는 날까지도 끈질기게 살아남아 거래되던 장수 컨트랙트'만 강제로 몰리게 됨!"
    ])

    set_notes(s4,
        "여기서 아주 흥미롭고 치명적인 문제가 시작됩니다. 머신러닝을 공부하신 분들은 다들 아시겠지만, "
        "시간 요소가 들어간 데이터에서는 랜덤하게 쪼개면 미래의 정보가 과거로 새어나가기 때문에(Data Leakage), "
        "반드시 과거 데이터로 학습하고 미래 데이터로 테스트하는 '시간순 분할(Temporal Split)'을 써야 합니다.\n\n"
        "그런데 생각해보십시오. 이미지나 문장은 하나의 점(Point)이지만, 스마트 컨트랙트는 첫 거래가 발생한 날부터 마지막 거래가 일어난 날까지 "
        "수개월, 혹은 수년간 계속 거래가 일어나는 '활동 기간(Lifetime)'을 가집니다.\n\n"
        "그렇다면 이 컨트랙트를 시간 순서대로 줄 세울 때, '어느 시점'을 그 컨트랙트의 타임스탬프로 보아야 할까요?\n"
        "기존의 유명 공개 벤치마크(GoG)는 데이터를 모아놓은 아카이브에서 가장 편리한 방법, 즉 '그 컨트랙트의 마지막 전송 시각($l_i$)'을 기준으로 줄을 세웠습니다.\n\n"
        "그런데 이 단순한 결정이 뒤에서 보실 엄청난 비극, 즉 테스트 세트의 사기 비율을 완전히 왜곡시키는 '표본 선택 편향'을 만들어냈습니다.",
        {
            "데이터 누출 (Data Leakage)":
                "테스트 시점에는 현실적으로 알 수 없는 미래의 정보나 타깃 레이블에 대한 힌트가 학습 데이터에 스며들어, 모델이 비정상적으로 높은 점수를 얻게 되는 현상입니다.",
            "시간순 분할 (Temporal Split)":
                "데이터를 무작위로 섞지 않고, 특정 과거 시점까지는 학습 데이터로, 그 이후 미래 시점은 테스트 데이터로 나누는 평가 방식입니다.",
            "관측 수명 (Observed Lifetime, $L_i$)":
                "컨트랙트의 첫 번째 유효 전송 시각($f_i$)부터 마지막 유효 전송 시각($l_i$)까지의 경과 시간($l_i - f_i$)을 의미합니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 5: 본 연구의 세 가지 핵심 질문 (RQ 1, 2, 3)
    # -------------------------------------------------------------
    s5 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s5)
    add_header(s5, "연구 목표", "본 연구가 체계적으로 검증하는 3가지 핵심 질문 (Research Questions)", "정렬 시점의 편향 규명부터 그래프 크기의 착시, 그리고 재사용 가능한 평가 프로토콜 제안까지")

    add_card(s5, Inches(0.8), Inches(2.2), Inches(3.6), Inches(4.7), "RQ1. 정렬 시점과 표본 편향", PRIMARY, PRIMARY_LIGHT, PRIMARY_ACCENT)
    add_bullets_to_card(s5, Inches(0.9), Inches(2.8), Inches(3.4), Inches(3.9), [
        "질문: 컨트랙트를 정렬하는 타임스탬프 기준(마지막 거래 vs 첫 거래)이 학습/검증/테스트 세트의 사기 비율을 어떻게 왜곡하는가?",
        "목표: 사기 토큰의 짧은 수명과 아카이브 수집 종료 시점이 결합하여 만드는 '생존자 편향(Survivor Bias)' 메커니즘을 수학적·실증적으로 규명.",
        "대안: 공정한 비교를 위한 '7일 유한 관측 코호트(Seven-Day Cohort)' 설계."
    ], font_size=Pt(12))

    add_card(s5, Inches(4.8), Inches(2.2), Inches(3.6), Inches(4.7), "RQ2. 그래프 크기 vs 위상 학습", PURPLE, PURPLE_LIGHT, PURPLE)
    add_bullets_to_card(s5, Inches(4.9), Inches(2.8), Inches(3.4), Inches(3.9), [
        "질문: GNN의 뛰어난 사기 탐지 성능 중, 순수 그래프 위상(Topology)이 아닌 '단순한 크기(노드/에지 수)'에서 오는 비율은 얼마인가?",
        "목표: 복잡한 GNN 모델을 단 1~4개의 개수만 쓰는 로지스틱 회귀(LR) 및 24차원 표 형식 모델(MLP, LightGBM)과 엄격히 대조.",
        "발견: GIN 풀링 연산의 정보 병목과 명시적 크기 주입의 극적인 효과 확인."
    ], font_size=Pt(12))

    add_card(s5, Inches(8.8), Inches(2.2), Inches(3.7), Inches(4.7), "RQ3. 평가 표준과 감사 절차", TEAL, TEAL_LIGHT, TEAL)
    add_bullets_to_card(s5, Inches(8.9), Inches(2.8), Inches(3.5), Inches(3.9), [
        "질문: 블록체인 사기 스크리닝 연구에서 독자가 점수를 신뢰하고 해석할 수 있으려면 어떤 검증 장치가 필요한가?",
        "목표: 타임스탬프 감사, 단순 개수 기준선 의무화, 한정된 검토 예산(Top-100 Alert Budget), 확률 보정(Calibration)을 포함한 체크리스트 수립.",
        "산출물: 완전 자동화된 CLI 감사 도구 및 완전 재현(Reproducibility) 패키지 공개."
    ], font_size=Pt(12))

    set_notes(s5,
        "저희 연구는 이러한 문제의식을 바탕으로 세 가지 명확한 연구 질문(RQ)을 세우고 이를 엄밀히 검증했습니다.\n\n"
        "첫 번째 질문 RQ1은 '정렬 기준 시점이 테스트 집합을 어떻게 바꾸는가?'입니다. "
        "마지막 거래로 정렬했을 때와 첫 거래로 정렬했을 때 데이터의 구성이 얼마나 달라지는지, "
        "그리고 이를 해결하기 위해 어떻게 공정한 평가 데이터셋을 다시 설계해야 하는지를 다룹니다.\n\n"
        "두 번째 질문 RQ2는 'GNN의 성능 중 얼마만큼이 단순한 그래프 크기(Size)에서 나오는가?'입니다. "
        "수많은 레이어의 메시지 패싱이 정말 필요한지, 아니면 '노드가 몇 개냐'는 단순한 카운트만으로도 사기를 잡을 수 있는지를 "
        "정형 머신러닝(LightGBM, MLP) 및 4개 개수 대조군과 1:1로 비교합니다.\n\n"
        "마지막 RQ3은 '앞으로 이 분야 연구자들이 착시에 빠지지 않으려면 어떤 평가 표준과 감사 프로토콜을 따라야 하는가?'입니다. "
        "저희가 고안한 4단계 감사 체크리스트와 의사결정 트리를 제시합니다.",
        {
            "연구 질문 (Research Questions, RQ)":
                "학술 논문에서 과학적 가설을 검증하기 위해 가장 핵심적으로 탐구하는 연구 과제들을 명시화한 것입니다.",
            "크기 대조군 (Count Controls)":
                "복잡한 딥러닝 모델의 성능이 데이터의 본질적 구조 때문인지, 아니면 단순한 데이터 볼륨(노드 개수, 에지 개수) 때문인지 가려내기 위해 개수 피처만을 입력으로 받는 통제용 기준선 모델입니다.",
            "감사 프로토콜 (Audit Protocol)":
                "실험 결과가 우연이나 데이터 누출, 편향된 분할로 인해 과장되지 않았는지 데이터 수집부터 평가까지 단계별로 검증하는 체계적 점검 절차입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 6: 데이터셋과 분석 환경 (Multi-Chain GoG)
    # -------------------------------------------------------------
    s6 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s6)
    add_header(s6, "연구 환경", "다중 체인 벤치마크(GoG)와 철저한 원천 데이터 무결성 감사", "이더리움, BSC, 폴리곤 3개 메인넷의 2억 6천만 건 원천 트랜잭션 로그를 바이트 단위로 재검증했습니다.")

    add_stat_card(s6, Inches(0.8), Inches(2.2), Inches(2.7), Inches(1.3), "24,316", "총 토큰 컨트랙트 수", "GoG 레이블 일대일 결합 완료", PRIMARY_ACCENT, PRIMARY_LIGHT)
    add_stat_card(s6, Inches(3.7), Inches(2.2), Inches(2.7), Inches(1.3), "2.68억+", "원천 전송 로그 (Rows)", "268,282,924행 전수 복원", TEAL, TEAL_LIGHT)
    add_stat_card(s6, Inches(6.6), Inches(2.2), Inches(2.7), Inches(1.3), "3개 메인넷", "다중 체인 분석", "Eth: 14,464 / BSC: 7,499 / Poly: 2,353", PURPLE, PURPLE_LIGHT)
    add_stat_card(s6, Inches(9.5), Inches(2.2), Inches(3.0), Inches(1.3), "Category 0", "사기 토큰 (Positive)", "러그풀/스캠/폰지 사기 레이블", CORAL, CORAL_LIGHT)

    add_card(s6, Inches(0.8), Inches(3.7), Inches(11.733), Inches(3.2), "엄격한 원천 동일성 관문 (Source Identity Gate)과 환경", TEXT_DARK)
    add_bullets_to_card(s6, Inches(1.0), Inches(4.3), Inches(11.3), Inches(2.4), [
        "원천 데이터 전수 재검증: 268,282,924개의 전송 행을 처음부터 다시 파싱하여 SHA-256 해시 검증 및 모든 타임스탬프 일치 확인.",
        "독립적 그래프 텐서 재구축: 아카이브 24,316개 및 7일 코호트 24,179개의 그래프 텐서(노드 특징, 에지 인덱스, 타임스탬프)가 원본과 100% 동일함을 확인한 뒤에만 모델 적합 착수.",
        "계산 및 소프트웨어 환경: Ubuntu 26.04 LTS, NVIDIA RTX 3090 GPU (24GB VRAM), Python 3.14.4, PyTorch 2.14.1, PyG 2.8.0, PyGOD 1.1.0.",
        "시드 고정 및 결정론적 재현: 신경망 모델은 5개 고정 시드(7, 17, 27, 37, 47), 머신러닝 모델(LR, LightGBM)은 완전 결정적 적합 수행."
    ])

    set_notes(s6,
        "저희가 분석에 사용한 데이터셋은 최신 탑티어 벤치마크인 Graphs-of-Graphs(GoG) 다중 체인 아카이브입니다.\n\n"
        "이 데이터셋에는 가장 활발한 3대 스마트 컨트랙트 블록체인인 이더리움 14,464개, 바이낸스 스마트 체인(BSC) 7,499개, "
        "폴리곤 2,353개로 총 24,316개의 실제 토큰 컨트랙트가 포함되어 있습니다.\n\n"
        "저희는 실험의 신뢰성을 담보하기 위해, 공개된 2억 6,800만 건 이상의 원천 전송 로그 파일을 바이트 단위로 처음부터 끝까지 다시 읽어서, "
        "단 하나의 트랜잭션 누락이나 왜곡이 없는지 SHA-256 체크섬으로 전수 검증했습니다. "
        "이 엄격한 '원천 동일성 관문'을 통과한 후에만 모델 학습을 시작했습니다.\n\n"
        "이 24,316개 컨트랙트 중 카테고리 0으로 라벨링된 컨트랙트가 바로 사기(스캠, 러그풀, 폰지) 토큰이며, "
        "우리의 머신러닝 모델이 맞춰야 할 '양성(Positive)' 클래스입니다.",
        {
            "다중 체인 (Multi-Chain)":
                "서로 다른 독립적인 블록체인 네트워크(Ethereum, BSC, Polygon 등)를 포괄하여 분석하는 환경을 의미합니다. 체인마다 수수료(Gas Fee)와 사용자 성향이 다릅니다.",
            "SHA-256 체크섬 (Checksum)":
                "데이터 파일의 내용이 단 1비트라도 바뀌면 완전히 다른 문자열이 생성되는 암호학적 해시 함수로, 원본 데이터가 변조되지 않았음을 증명하는 디지털 지문입니다.",
            "양성 클래스 (Positive Class, Label 0)":
                "이상 탐지 및 사기 탐지 문제에서 우리가 탐지해내고자 하는 핵심 관심 대상(여기서는 사기성 스마트 컨트랙트)을 뜻합니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 7: [RQ1] 정렬 시점이 테스트 집합을 완전히 바꾼다
    # -------------------------------------------------------------
    s7 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s7)
    add_header(s7, "RQ1 결과", "정렬 시점이 테스트 집합을 완전히 바꾼다 (충격적인 수치)", "동일한 24,316개 컨트랙트에서 정렬 기준만 바꿨을 뿐인데, 테스트 세트의 사기 비율이 2.93%에서 56.99%로 폭등합니다.")

    # Two big comparison cards
    add_card(s7, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "1. 마지막 전송 정렬 (기존 아카이브 벤치마크)", PRIMARY)
    add_bullets_to_card(s7, Inches(0.9), Inches(2.8), Inches(5.4), Inches(3.9), [
        "정렬 기준: 각 컨트랙트의 마지막 전송 시각($t_i = l_i$).",
        "학습 집합 (Train, 70%): 양성 6,783 / 17,021개 (**양성률 39.85%**).",
        "검증 집합 (Val, 15%): 양성 308 / 3,647개 (**양성률 8.45%**).",
        "테스트 집합 (Test, 15%): 양성 107 / 3,648개 (**양성률 2.93%**).",
        "테스트 시간 범위: **단 18시간 57분** (68,230초)에 불과!\n $\\rightarrow$ 아카이브 종료일 당일의 거래만 테스트 세트에 들어감.",
        "문제점: 학습할 때는 사기 비율이 40%였는데, 테스트할 때는 3%도 안 되는 극심한 불균형 발생!"
    ])

    add_card(s7, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "2. 첫 전송 정렬 (현실적 론칭 시점 기준)", CORAL)
    add_bullets_to_card(s7, Inches(6.9), Inches(2.8), Inches(5.5), Inches(3.9), [
        "정렬 기준: 각 컨트랙트의 최초 배포 및 첫 전송 시각($t_i = f_i$).",
        "학습 집합 (Train, 70%): 양성 2,518 / 17,021개 (**양성률 14.79%**).",
        "검증 집합 (Val, 15%): 양성 2,601 / 3,647개 (**양성률 71.32%**).",
        "테스트 집합 (Test, 15%): 양성 2,079 / 3,648개 (**양성률 56.99%**).",
        "경사의 정반대 역전: 39.85% $\\rightarrow$ 2.93%로 급감하던 사기 비율이, 14.79% $\\rightarrow$ **56.99%로 정반대 폭등**!",
        "사기 비율 변화 폭: 테스트 세트 사기 비율이 **2.93%에서 56.99%로 무려 19.5배 급변**!",
        "시사점: 동일한 데이터셋에서 정렬 타임스탬프 하나 바꿨을 뿐인데 완전히 다른 테스트 환경이 만들어짐!"
    ])

    set_notes(s7,
        "자, 이제 RQ1의 첫 번째 결과입니다. 이 슬라이드의 숫자는 논문에서 가장 충격적인 발견 중 하나입니다.\n\n"
        "왼쪽 상자를 보시면, 기존 공개 벤치마크처럼 컨트랙트의 '마지막 전송 시각($l_i$)'으로 정렬했을 때의 결과입니다. "
        "학습 데이터에서는 사기(양성) 비율이 약 40%에 달했는데, 테스트 세트로 넘어가면 사기 비율이 2.93%로 뚝 떨어집니다. "
        "게다가 테스트 세트에 들어간 컨트랙트들은 아카이브가 끝나기 직전 단 18시간 57분 동안 마지막 거래를 일으킨 컨트랙트들뿐이었습니다.\n\n"
        "그런데 오른쪽을 보십시오. 완전히 똑같은 24,316개 컨트랙트를 단지 '첫 번째 거래 시각($f_i$)', 즉 코인이 처음 시장에 나온 날짜 기준으로 정렬해 보았습니다. "
        "어떤 일이 벌어졌을까요? 학습 집합에서는 14.79%였던 사기 비율이, 테스트 집합에서는 56.99%로 정반대로 폭등했습니다!\n\n"
        "테스트 세트의 사기 비율이 2.93%에서 56.99%로 무려 19.5배나 바뀐 것입니다. "
        "모델의 성능 지표인 AP(Average Precision)는 테스트 세트의 사기 비율에 비례하는데, "
        "정렬 기준 하나로 테스트 세트 자체가 완전히 다른 문제가 되어버린 것입니다.",
        {
            "양성 비율 (Prevalence)":
                "전체 데이터 중에서 우리가 찾고자 하는 목표 클래스(사기 컨트랙트)가 차지하는 실제 백분율입니다. 불균형 데이터 평가에서 기준선이 됩니다.",
            "Prevalence Shift (양성 비율 전이)":
                "학습 데이터와 테스트 데이터 간에 양성 클래스의 비율이 크게 달라지는 현상으로, 모델의 확률 예측과 정밀도 지표를 심각하게 왜곡시킵니다.",
            "Average Precision (AP)":
                "정밀도-재현율(PR) 곡선 아래의 면적을 나타내는 지표로, 무작위로 예측했을 때의 기댓값이 바로 그 데이터셋의 '양성 비율(Prevalence)'과 같습니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 8: [RQ1 심화] 생존자 편향(Survivor Bias) 메커니즘
    # -------------------------------------------------------------
    s8 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s8)
    add_header(s8, "RQ1 심화", "사기 토큰의 짧은 수명과 아카이브의 생존자 편향 (Survivor Bias)", "사기꾼은 자금을 챙겨 도망치지만, 정상 프로젝트는 수년간 살아남습니다. 이 수명 차이가 편향을 만듭니다.")

    # Image left
    img_path_s8 = os.path.join(FIGURES_DIR, "selection_audit-1.png")
    if os.path.exists(img_path_s8):
        s8.shapes.add_picture(img_path_s8, Inches(0.8), Inches(2.2), width=Inches(5.8))
    else:
        add_card(s8, Inches(0.8), Inches(2.2), Inches(5.8), Inches(4.7), "Figure 2: Selection Audit")

    # Content right
    add_card(s8, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "관측 수명(Lifetime)의 극단적 비대칭", TEXT_DARK)
    add_bullets_to_card(s8, Inches(7.0), Inches(2.8), Inches(5.3), Inches(3.9), [
        "수명 중앙값의 극단적 차이: \n • 사기(양성) 토큰 수명 중앙값: **0.671일 (약 16시간)**!\n • 정상(음성) 토큰 수명 중앙값: **608.447일 (약 1.7년)**!",
        "이더리움 메인넷 수명 격차: \n • 사기 토큰: 0.525일 (약 12.6시간) vs 정상 토큰: 717.143일 (약 2년)!",
        "생존자 편향의 메커니즘: \n 1) 사기 토큰은 발행 직후 하루도 안 되어 러그풀을 감행하고 거래가 종료됨.\n 2) 마지막 거래($l_i$)로 줄을 세우면, 아카이브 수집 종료 시점(2024년 2월) 근처까지 수년간 살아남은 '정상 토큰'들만 테스트 세트에 진입.\n 3) 사기 토큰은 과거 시점에 이미 거래가 끝나 학습 세트에 갇혀버림.",
        "결론: 아카이브의 마지막 거래 정렬은 테스트 세트에서 사기 토큰을 인위적으로 배제하는 치명적인 **사후 선택 편향(Post-hoc Selection Bias)**을 유발함!"
    ], font_size=Pt(12))

    set_notes(s8,
        "왜 이런 기괴한 현상이 발생하는 걸까요? 그 비밀은 바로 컨트랙트의 '수명(Lifetime, $L_i = l_i - f_i$)'에 있습니다.\n\n"
        "슬라이드의 누적 분포 함수(ECDF) 그래프와 수치를 봐주십시오.\n"
        "사기(스캠, 러그풀) 토큰의 수명 중앙값은 얼마일까요? 놀랍게도 단 '0.671일', 즉 16시간에 불과합니다. "
        "사기꾼들은 코인을 만들어서 투자자 돈을 털어먹고 나면 몇 시간 만에 거래를 중단하고 잠적해 버립니다. "
        "반면에 정상적인 프로젝트 토큰들의 수명 중앙값은 '608일', 즉 1.7년 이상 지속적으로 거래됩니다.\n\n"
        "그렇기 때문에 '마지막 거래 시각'으로 정렬하면 어떤 일이 생길까요? "
        "아카이브의 마지막 날까지 살아남아 거래를 일으키는 녀석들은 97% 이상이 '수명이 긴 정상 토큰'들일 수밖에 없습니다! "
        "사기 토큰들은 이미 몇 달 전, 몇 년 전에 수명이 끝나서 과거 학습 데이터 영역에 다 갇혀버린 것이죠.\n\n"
        "이것이 통계학에서 말하는 전형적인 '생존자 편향(Survivor Bias)'입니다. "
        "우리가 미래 시점을 평가한다고 믿었던 테스트 데이터가, 사실은 아카이브 끝까지 살아남은 정상 토큰들만 골라 담은 편향된 그릇이었던 것입니다.",
        {
            "생존자 편향 (Survivor Bias)":
                "살아남은 표본들만 선택적으로 관측하여 통계를 낼 때 발생하는 대표적인 왜곡입니다. 2차 세계대전 당시 귀환한 전투기의 총탄 자국만 보고 장갑을 덧대려 했던 일화로 유명합니다.",
            "누적 분포 함수 (ECDF, Empirical Cumulative Distribution Function)":
                "데이터 표본들이 특정 값 이하일 확률을 누적해서 계단 형태로 나타낸 통계적 시각화 그래프입니다.",
            "사후 선택 편향 (Post-hoc Selection Bias)":
                "사건이 모두 끝난 뒤 아카이브 전체를 보고 특정 조건(예: 마지막 거래 시점)으로 표본을 선별함으로써 발생하는 편향입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 9: 공정한 평가를 위한 대안: '7일 관측 코호트'
    # -------------------------------------------------------------
    s9 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s9)
    add_header(s9, "연구 방법", "공정한 평가를 위한 대안: '7일 관측 코호트(Seven-Day Cohort)' 설계", "모든 컨트랙트에 첫 거래 후 공평하게 7일의 시간만 부여하여, 실제 조기 스크리닝 환경을 재현합니다.")

    add_card(s9, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "1. 7일 관측 코호트 (Seven-Day Cohort)의 원리", TEAL)
    add_bullets_to_card(s9, Inches(0.9), Inches(2.8), Inches(5.4), Inches(3.9), [
        "유한 관측 창 (Finite Observation Horizon): \n 모든 컨트랙트에 대해 첫 전송 시각($f_i$)부터 정확히 7일($t_i = f_i + 7\\text{일}$) 동안의 트랜잭션만 관측 허용.",
        "동일한 관측 예산 부여: 정상 토큰이라고 해서 2년 치 데이터를 다 보지 않고, 사기 토큰과 똑같이 '초기 7일간의 거래 그래프'만 모델에 입력.",
        "정렬 및 분할 기준: 각 컨트랙트의 관측 마감 시점($t_i$) 순서로 시간순 정렬하여 Train(70%)/Val(15%)/Test(15%) 분할.",
        "표본 수 보존: 24,316개 중 아카이브 경계 조건을 만족하는 24,179개 컨트랙트(99.4%)를 온전히 유지."
    ])

    add_card(s9, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "2. 실무 보안 환경과의 정합성 및 특성", PRIMARY)
    add_bullets_to_card(s9, Inches(6.9), Inches(2.8), Inches(5.5), Inches(3.9), [
        "현실적인 조기 경보(Early Warning) 시나리오: \n 신규 토큰이 론칭된 직후 1주일간의 트랜잭션을 보고 사기 여부를 신속히 스크리닝하는 실무 보안팀의 운영 환경과 완벽히 부합.",
        "사기 토큰의 부당한 탈락 방지: 7일 이내에 활동이 끝난 단기 사기 토큰도 모두 테스트 세트에 정상 진입.",
        "테스트 세트 사기 비율: **56.16%** (2,037 / 3,627개).\n $\\rightarrow$ 신규 발행 토큰 생태계에서 사기 토큰이 차지하는 실제 비율을 충실히 반영.",
        "비교 기준 확립: 아카이브 코호트(장기 생존 정상 토큰 위주)와 7일 코호트(초기 활동 기준)를 분리하여 독립 평가."
    ])

    set_notes(s9,
        "그렇다면 이 편향을 어떻게 해결해야 할까요? "
        "저희는 누구는 3년 치 데이터를 다 들여다보고, 누구는 하루 치밖에 못 보는 불공정성을 없애기 위해 "
        "'7일 관측 코호트(Seven-Day Cohort)'를 새롭게 설계했습니다.\n\n"
        "원리는 매우 간단하고 합리적입니다. "
        "모든 스마트 컨트랙트에 대해, 그 컨트랙트가 세상에 처음 태어난 첫 전송 시점($f_i$)부터 딱 일주일, 즉 7일($t_i = f_i + 7$일) 동안 발생한 거래만 잘라서 모델에게 보여주는 것입니다.\n\n"
        "이 방식은 실제 보안 현장과도 완벽하게 일치합니다. 거래소나 보안 회사는 토큰이 발행되고 몇 달 뒤에 뒷북을 치는 것이 아니라, "
        "토큰이 상장되거나 발행된 초기 며칠 동안의 거래 형태를 보고 사기인지 아닌지를 '조기 스크리닝'해야 하기 때문입니다.\n\n"
        "이 7일 코호트에서는 단기 사기 토큰들이 탈락하지 않고 정상적으로 포함되어, 테스트 세트의 사기 비율이 56.16%를 기록합니다. "
        "이제 우리는 기존의 '아카이브 코호트'와 현실적인 '7일 코호트'라는 두 가지 환경에서 모델들을 공정하게 검증할 수 있게 되었습니다.",
        {
            "유한 관측 창 (Finite Observation Horizon)":
                "각 개체를 관측하는 기간을 일정 시간 길이(여기서는 7일)로 엄격히 제한하여, 수명이 긴 개체와 짧은 개체 간의 정보 비대칭을 없애는 연구 설계입니다.",
            "Cutoff ($t_i$)":
                "특정 컨트랙트 $i$에 대해 모델이 볼 수 있는 데이터의 마지막 허용 시각입니다. $t_i$ 이후에 일어난 거래는 미래 정보로 간주되어 모델 입력에서 엄격히 차단됩니다.",
            "조기 경보 (Early Warning)":
                "사고나 피해가 완전히 확산되기 전, 초기 단계의 징후를 포착하여 사전에 위험을 경고하는 보안 방어 시스템입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 10: 전체 연구 프레임워크 (Figure 1 아키텍처)
    # -------------------------------------------------------------
    s10 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s10)
    add_header(s10, "연구 설계", "4단계 평가 및 감사 프레임워크 파이프라인 (Figure 1)", "데이터 수집부터 이중 표현, 통제된 모델 비교, 사후 감사까지 체계적인 4-Phase 아키텍처 구축")

    # Image
    img_path_s10 = os.path.join(FIGURES_DIR, "fig_study_design-1.png")
    if os.path.exists(img_path_s10):
        s10.shapes.add_picture(img_path_s10, Inches(0.8), Inches(2.2), width=Inches(11.733))
    else:
        # Fallback to fig_tds_architecture.png
        img_fallback = os.path.join(FIGURES_DIR, "fig_tds_architecture.png")
        if os.path.exists(img_fallback):
            s10.shapes.add_picture(img_fallback, Inches(0.8), Inches(2.2), width=Inches(11.733))
        else:
            add_card(s10, Inches(0.8), Inches(2.2), Inches(11.733), Inches(4.7), "Figure 1: Framework Pipeline")

    set_notes(s10,
        "이 슬라이드는 본 논문의 전체 연구 프레임워크를 보여주는 Figure 1 구조도입니다.\n\n"
        "파이프라인은 4개의 체계적인 단계(Phase)로 구성되어 있습니다:\n\n"
        "• Phase 1 (Ingestion & Observation): 이더리움, BSC, 폴리곤의 2억 6,800만 건 트랜잭션을 수집하고, "
        "기존 아카이브 방식($t_i = l_i$)과 7일 코호트 방식($t_i = f_i + 7d$)으로 엄격하게 관측 창(Cutoff)을 분리합니다.\n\n"
        "• Phase 2 (Dual Representation): 동일한 컨트랙트 데이터를 두 가지 형태로 표현합니다. "
        "GNN을 위한 '최근 128개 전송 에지와 노드 차수 특징을 담은 그래프 위상 표현'과, "
        "정형 ML을 위한 '노드 수, 에지 수, 차수 통계량 등 24차원 표 형식 요약 표현'입니다.\n\n"
        "• Phase 3 (Controlled Architectures): 모델의 비교군을 통제합니다. 기본 GIN-0뿐만 아니라, "
        "크기 정보를 추가한 GIN-size, 합 풀링을 쓴 GIN-sum, 그리고 24차원 MLP와 LightGBM, 단순 개수 LR을 나란히 비교합니다.\n\n"
        "• Phase 4 (Audit & Calibration): 단순히 점수만 보고 끝내는 것이 아니라, "
        "온도 스케일링을 통한 확률 보정, 관측 수명 오라클 진단, 그리고 연구 재현성을 위한 감사 체크리스트를 통과시킵니다.",
        {
            "이중 표현 (Dual Representation)":
                "동일한 원천 데이터를 그래프 구조(노드/에지 연결 관계)와 표 형식 요약 통계량(노드 수, 평균 차수 등)의 두 가지 형태로 동시에 변환하여 공정하게 비교하는 방식입니다.",
            "온도 스케일링 (Temperature Scaling, TS)":
                "딥러닝 모델이 출력하는 로짓(Logit) 값을 단 하나의 학습된 양수 파라미터 $T$(온도)로 나누어 소프트맥스 확률의 과신(Overconfidence)을 교정하는 가장 표준적인 확률 보정 기법입니다.",
            "감사 게이트 (Auditable Output Gate)":
                "보고된 점수가 통계적·방법론적 결함 없이 산출되었는지 최종 검증하는 검증 관문입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 11: 통제된 비교 모델군 (Model Suite)
    # -------------------------------------------------------------
    s11 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s11)
    add_header(s11, "실험 설정", "공정한 대조를 위한 4개 군 모델 패널 (Controlled Model Suite)", "GNN의 위상 학습 능력을 엄밀히 검증하기 위해 동일한 정보와 조율 예산을 부여한 4개 군을 구성했습니다.")

    add_card(s11, Inches(0.8), Inches(2.2), Inches(5.6), Inches(2.3), "1. 그래프 신경망 (GNN) 계열", PURPLE)
    add_bullets_to_card(s11, Inches(0.9), Inches(2.7), Inches(5.4), Inches(1.7), [
        "GIN-0 (Standard): 2계층 GIN (너비 48, 드롭아웃 0.3), 평균-최대(Mean-Max) 풀링, 헤드에 체인 코드만 결합. (명시적 크기 정보 없음).",
        "GIN-size (Size-Augmented): GIN-0 구조에 예측 헤드로 $\\log(1+|V|)$와 $\\log(1+|E|)$를 명시적으로 결합.",
        "GIN-sum: 그래프 레벨 풀링으로 합 풀링(Sum Readout)을 적용하여 노드 수 스케일을 보존."
    ], font_size=Pt(11.5))

    add_card(s11, Inches(6.8), Inches(2.2), Inches(5.7), Inches(2.3), "2. 정형 머신러닝 (Tabular Controls)", PRIMARY)
    add_bullets_to_card(s11, Inches(6.9), Inches(2.7), Inches(5.5), Inches(1.7), [
        "Summary MLP: 24차원 통계량(노드/에지 수, 차수 통계 등)을 입력받는 1-은닉층(너비 48) 인공신경망.",
        "LightGBM: 24개 특징 기반 그래디언트 부스팅 트리 (검증 AP 기반 조기 종료 및 6셀 튜닝 그리드 일치).",
        "Logistic Regression (LR): 24개 요약 특징 기반 균형 클래스 가중치 L2 정규화 선형 분류기."
    ], font_size=Pt(11.5))

    add_card(s11, Inches(0.8), Inches(4.7), Inches(5.6), Inches(2.2), "3. 크기 대조군 (Count Controls)", CORAL)
    add_bullets_to_card(s11, Inches(0.9), Inches(5.2), Inches(5.4), Inches(1.6), [
        "단순 개수 LR (Count-Only): \n 복잡한 위상이나 차수 통계 없이, **단 1~4개의 개수**(보존 노드 수, 에지 수, 전체 이력 노드 수, 에지 수)만 쓰는 로지스틱 회귀.",
        "목적: 순수 그래프 크기(Size) 정보만으로 사기가 얼마나 잘 분류되는지 하한선(Baseline) 측정."
    ], font_size=Pt(11.5))

    add_card(s11, Inches(6.8), Inches(4.7), Inches(5.7), Inches(2.2), "4. 비지도 이상 탐지군 (Unsupervised GAD)", TEAL)
    add_bullets_to_card(s11, Inches(6.9), Inches(5.2), Inches(5.5), Inches(1.6), [
        "Isolation Forest: 레이블 없이 24개 요약 특징 공간에서 트리 고립도로 이상치 점수 산출.",
        "PyGOD 3종: DOMINANT (그래프 오토인코더), CoLA (대조 학습), OCGNN (원클래스 신경망).",
        "점수 방향 사전 고정: 사후적으로 결과를 보고 방향을 뒤집지 않고 원래 목적 함수 정의대로 엄격 평가."
    ], font_size=Pt(11.5))

    set_notes(s11,
        "실험에 사용된 모델군을 설명드리겠습니다. GNN의 가치를 올바르게 평가하려면 철저하게 통제된 대조군이 필요합니다.\n\n"
        "첫째, GNN 계열에서는 가장 강력한 그래프 표현력을 가진 GIN(Graph Isomorphism Network)을 기준으로 삼았습니다. "
        "특히 기본 GIN-0 외에도, 헤드에 노드 수와 에지 수를 직접 붙여준 GIN-size, 그리고 합 풀링을 쓴 GIN-sum을 준비했습니다.\n\n"
        "둘째, 정형 머신러닝 계열에서는 그래프의 메시지 패싱 없이 노드 수, 에지 수, 차수 통계량 등 24개의 요약 수치만 사용하는 "
        "Summary MLP와 현업에서 널리 쓰이는 LightGBM 트리를 대조군으로 세웠습니다.\n\n"
        "셋째, 가장 결정적인 대조군인 '크기 대조군(Count Controls)'입니다. "
        "이 모델은 24개 특징도 아니고, 딱 1개(노드 수) 혹은 4개(노드·에지 수)의 단순 카운트만 가지고 로지스틱 회귀를 돌립니다.\n\n"
        "넷째, 레이블 없이 학습하는 비지도 이상 탐지(Unsupervised GAD) 모델들인 DOMINANT, CoLA, Isolation Forest 등을 포함시켜, "
        "지도 학습과 비지도 학습의 차이도 검증했습니다.",
        {
            "풀링/리드아웃 (Readout/Pooling)":
                "그래프 내 모든 개별 노드의 임베딩 벡터를 모아서 하나의 그래프 전체를 대표하는 단일 벡터로 합치는 연산입니다. 대표적으로 평균(Mean), 최대(Max), 합(Sum) 풀링이 있습니다.",
            "LightGBM":
                "대규모 정형(Tabular) 데이터에서 최고의 속도와 정확도를 자랑하는 리프 중심 트리 분할 기반의 그래디언트 부스팅 머신러닝 라이브러리입니다.",
            "PyGOD":
                "그래프 이상 탐지(Graph Anomaly Detection)를 위한 다양한 최신 알고리즘들을 통일된 인터페이스로 제공하는 파이썬 오픈소스 라이브러리입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 12: [RQ2] 아카이브 코호트 결과: 단순 개수의 충격
    # -------------------------------------------------------------
    s12 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s12)
    add_header(s12, "RQ2 결과", "아카이브 코호트 결과: \"단 4개의 개수만으로 GIN을 따라잡는다\"", "2계층 메시지 패싱 딥러닝 모델의 성능을, 단 4개의 노드/에지 개수만 쓰는 로지스틱 회귀가 재현했습니다.")

    add_stat_card(s12, Inches(0.8), Inches(2.2), Inches(2.7), Inches(1.3), "0.4524", "가중 BCE GIN", "복잡한 2계층 그래프 신경망", PURPLE, PURPLE_LIGHT)
    add_stat_card(s12, Inches(3.7), Inches(2.2), Inches(2.7), Inches(1.3), "0.4751", "Summary MLP", "24개 요약 특징 (GIN 상회!)", PRIMARY_ACCENT, PRIMARY_LIGHT)
    add_stat_card(s12, Inches(6.6), Inches(2.2), Inches(2.7), Inches(1.3), "0.4438", "4개 개수 LR", "노드/에지 수 단 4개만 사용!", CORAL, CORAL_LIGHT)
    add_stat_card(s12, Inches(9.5), Inches(2.2), Inches(3.0), Inches(1.3), "0.0293", "무작위 기준 (Prevalence)", "테스트 세트 사기 비율", TEXT_MUTED, BG_COLOR)

    add_card(s12, Inches(0.8), Inches(3.7), Inches(11.733), Inches(3.2), "아카이브 코호트 (양성률 2.93%) 주요 결과 및 비교 분석", TEXT_DARK)
    add_bullets_to_card(s12, Inches(1.0), Inches(4.3), Inches(11.3), Inches(2.4), [
        "평가 지표: Average Precision (AP). 무작위 분류 시의 AP는 양성 비율인 0.0293에 불과함.",
        "GNN vs 정형 모델: 2계층 GIN의 AP는 0.4524인 반면, 24개 요약 특징만 쓴 MLP는 **AP 0.4751**로 오히려 GIN을 앞섬!",
        "단순 개수 기준선의 충격적인 위력: \n • **단 4개의 개수**($\\log(1+|V|), \\log(1+|E|)$ 등)만 쓰는 로지스틱 회귀가 **AP 0.4438** 달성! (GIN 0.4524와 사실상 동등)\n • 보존 노드 수 단 1개만 쓰는 LR도 AP 0.2354 (무작위 기준 0.0293 대비 8배의 탐지력).",
        "비지도 이상 탐지기의 참패: Isolation Forest는 AP 0.0170으로 무작위 기준(0.0293)보다도 낮은 충격적 성능을 보임.",
        "핵심 시사점: 아카이브 환경에서 GIN이 높은 AP를 낸 주된 이유는 복잡한 위상 패턴을 학습해서가 아니라, **'사기 토큰은 정상 토큰보다 트랜잭션 수와 노드 수가 훨씬 적다'는 단순한 크기 규칙**을 포착했기 때문!"
    ])

    set_notes(s12,
        "자, 이제 RQ2의 핵심 결과입니다. 아카이브 코호트에서 각 모델들의 성능(AP)을 비교한 결과입니다.\n\n"
        "테스트 세트의 사기 비율이 2.93%이므로, 무작위로 순위를 매기면 AP는 0.0293이 나옵니다. "
        "여기에 복잡한 그래프 신경망인 2계층 GIN을 돌렸더니 AP가 0.4524가 나왔습니다. "
        "기존 연구들이라면 'GNN이 0.45라는 훌륭한 탐지 성능을 냈다!'고 자랑스럽게 논문을 썼을 것입니다.\n\n"
        "하지만 저희의 대조군들을 보십시오. "
        "첫째, 메시지 패싱을 전혀 쓰지 않고 단순 요약 통계량 24개만 넣은 MLP가 AP 0.4751로 GIN보다 더 높은 점수를 냈습니다.\n\n"
        "둘째, 더 충격적인 것은 '4개 개수 LR'입니다. 그래프 위상도 없고, 차수 통계도 없습니다. "
        "오직 '노드가 몇 개냐, 에지가 몇 개냐'는 단순 개수 4개만 넣고 가장 기본적인 로지스틱 회귀를 돌렸더니 AP가 얼마가 나왔을까요? "
        "놀랍게도 '0.4438'이 나왔습니다! 복잡한 GIN의 0.4524와 소수점 둘째 자리까지 똑같습니다.\n\n"
        "이것이 무엇을 뜻할까요? "
        "GNN이 복잡한 자금 세탁 위상을 학습해서 사기를 맞춘 것이 아니라, "
        "단지 '사기 토큰은 노드와 거래 개수가 작다'는 지극히 당연한 크기(Size) 정보를 읽고 있었을 뿐이라는 사실을 적나라하게 보여줍니다.",
        {
            "Average Precision (AP)":
                "모델이 예측한 확률 순서대로 나열했을 때 상위권에 실제 사기가 얼마나 집중되어 있는지를 나타내는 종합 랭킹 지표입니다. 1에 가까울수록 완벽합니다.",
            "로지스틱 회귀 (Logistic Regression, LR)":
                "입력 피처들의 선형 결합에 시그모이드 함수를 취해 확률을 추정하는 가장 기본적이고 해석 가능한 선형 분류 모델입니다.",
            "크기 규칙 (Size Rule)":
                "사기성 프로젝트는 생성된 지 얼마 안 되어 사용자 수(노드 수)와 거래량(에지 수)이 정상 프로젝트에 비해 현저히 적다는 단순 물리적 특성입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 13: [RQ2 심화] 7일 코호트 결과: 크기(Size)가 성능을 결정한다
    # -------------------------------------------------------------
    s13 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s13)
    add_header(s13, "RQ2 심화", "7일 코호트 결과: GIN 성능 격차의 열쇠는 '그래프 크기(Size)'", "기본 GIN의 부진은 구조 학습 실패가 아니라, 풀링 연산에서 크기 정보가 소실되었기 때문이었습니다.")

    add_stat_card(s13, Inches(0.8), Inches(2.2), Inches(2.7), Inches(1.3), "0.6418", "기본 GIN-0", "Mean-Max 풀링 (크기 미제공)", TEXT_MUTED, BG_COLOR)
    add_stat_card(s13, Inches(3.7), Inches(2.2), Inches(2.7), Inches(1.3), "0.9445", "GIN-size (+0.3027)", "헤드에 log|V|, log|E| 명시 결합", PRIMARY_ACCENT, PRIMARY_LIGHT)
    add_stat_card(s13, Inches(6.6), Inches(2.2), Inches(2.7), Inches(1.3), "0.9529", "GIN-sum (+0.3111)", "Sum 풀링 (노드 수 스케일 보존)", PURPLE, PURPLE_LIGHT)
    add_stat_card(s13, Inches(9.5), Inches(2.2), Inches(3.0), Inches(1.3), "0.9632", "LightGBM", "24개 요약 특징 트리 모델", TEAL, TEAL_LIGHT)

    add_card(s13, Inches(0.8), Inches(3.7), Inches(11.733), Inches(3.2), "7일 코호트 (양성률 56.16%) 크기 판독(Readout) 비교의 결정적 발견", TEXT_DARK)
    add_bullets_to_card(s13, Inches(1.0), Inches(4.3), Inches(11.3), Inches(2.4), [
        "기본 GIN-0의 급격한 성능 저하: 정형 모델(MLP 0.9582, LightGBM 0.9632)에 비해 기본 GIN-0은 **AP 0.6418**로 크게 뒤처짐.",
        "원인 분석 (Information Bottleneck): \n • 기본 GIN-0은 노드 임베딩을 합칠 때 '평균-최대(Mean-Max)' 풀링을 사용.\n • 평균과 최댓값은 그래프가 10개 노드이든 10,000개 노드이든 스케일이 정규화되어, **'그래프의 전체 크기(노드 수 $|V|$)' 정보가 완전히 소실**됨!",
        "크기 주입의 극적인 반전 (Ablation Discovery): \n • **GIN-size**: 예측 헤드에 단지 $\\log(1+|V|)$와 $\\log(1+|E|)$ 딱 2개의 크기 피처를 이어 붙여주자, **AP가 0.6418에서 0.9445로 +0.3027 폭등**!\n • **GIN-sum**: 풀링 방식을 합(Sum) 풀링으로 바꾸어 노드 수 비례 스케일을 살리자, **AP가 0.9529로 상승**하여 MLP와 사실상 대등해짐.",
        "결론: GIN과 표 형식 모델 간의 거대한 성능 격차는 위상 학습 능력이 아니라, 단지 **'그래프 크기 정보에 모델이 직접 접근할 수 있는가'**에 의해 결정됨!"
    ])

    set_notes(s13,
        "자, 이번에는 실무 환경인 '7일 코호트'에서의 결과를 살펴보겠습니다. 여기서 아주 흥미로운 반전이 일어납니다.\n\n"
        "7일 코호트에서는 정형 머신러닝인 MLP(0.9582)와 LightGBM(0.9632)이 0.96에 달하는 엄청나게 높은 AP를 기록했습니다. "
        "그런데 표준적인 2계층 GIN-0을 돌려보니 AP가 0.6418로 무려 0.3점이나 뒤처지는 참패를 겪었습니다.\n\n"
        "왜 GNN이 정형 모델보다 이렇게 못했을까요? 'GNN의 구조 학습이 실패한 걸까요?'\n"
        "저희는 GNN의 수학적 구조를 파고들었습니다. 표준 GIN은 그래프 레벨의 표현을 만들 때 노드 임베딩들의 '평균(Mean)'과 '최댓값(Max)'을 취합니다. "
        "그런데 평균을 내버리면 노드가 5개인 그래프나 500개인 그래프나 스케일이 비슷해져서, 정작 가장 중요한 정보인 '그래프의 전체 크기(노드 수 $|V|$)' 정보가 병목에 걸려 사라져버리는 것입니다!\n\n"
        "그래서 저희가 실험을 해보았습니다. "
        "기본 GIN-0의 마지막 분류 헤드에 '노드 수 $\\log|V|$'와 '에지 수 $\\log|E|$' 딱 두 개의 숫자를 그냥 이어 붙여주었습니다(GIN-size). "
        "결과가 어떻게 되었을까요? "
        "놀랍게도 AP가 0.6418에서 **0.9445로 단숨에 +0.3027이나 수직 상승**했습니다!\n\n"
        "또한 합 풀링을 쓴 GIN-sum도 0.9529를 기록했습니다. "
        "즉, GNN이 표 형식 모델에 뒤처졌던 유일한 이유는 구조를 못 읽어서가 아니라, '크기 정보가 정규화 연산에서 잘려나갔기 때문'이었습니다. "
        "크기만 주면 GNN도 표 형식 모델만큼 점수가 올라옵니다.",
        {
            "정보 병목 (Information Bottleneck)":
                "신경망의 특정 계층이나 연산(예: 평균 풀링)을 거치면서 하류 태스크 분류에 필수적인 원천 정보(예: 전체 노드 개수)가 압축 및 소실되는 현상입니다.",
            "합 풀링 (Sum Readout)":
                "그래프 내 모든 노드의 임베딩 벡터를 단순 합산하는 풀링 연산입니다. 노드 개수가 많을수록 합산 벡터의 크기가 자연스럽게 커지므로 크기 정보가 보존됩니다.",
            "GIN-size 아키텍처":
                "본 연구에서 제안한 통제 모델로, GNN 인코더 출력 벡터에 명시적인 노드 수와 에지 수 로그값을 결합하여 예측 헤드로 전달하는 구조입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 14: 양성 비율 보정 비교와 관측 창 민감도
    # -------------------------------------------------------------
    s14 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s14)
    add_header(s14, "심층 분석", "양성 비율(Prevalence) 보정 비교와 관측 창 민감도 분석", "양성 비율 차이에 따른 착시를 제거하고, 관측 기간(1일~14일) 변화에도 견고한 일관성을 입증했습니다.")

    # Two images side by side
    img_left = os.path.join(FIGURES_DIR, "readout_comparison-1.png")
    img_right = os.path.join(FIGURES_DIR, "observation_windows-1.png")

    if os.path.exists(img_left):
        s14.shapes.add_picture(img_left, Inches(0.8), Inches(2.2), width=Inches(5.6))
    else:
        add_card(s14, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "Figure: Readout Comparison")

    if os.path.exists(img_right):
        s14.shapes.add_picture(img_right, Inches(6.8), Inches(2.2), width=Inches(5.7))
    else:
        add_card(s14, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "Figure: Observation Windows")

    set_notes(s14,
        "이 슬라이드는 논문의 심층 분석 중 두 가지 핵심 시각화를 보여줍니다.\n\n"
        "첫째, 왼쪽 그래프(Readout Comparison)입니다. "
        "두 코호트의 원본 AP는 양성 비율이 2.93%와 56.16%로 서로 다르기 때문에 절대 수치를 직접 비교할 수 없습니다. "
        "그래서 저희는 두 코호트 모두에서 테스트 세트의 사기 비율을 똑같이 '2.93%'로 통제하는 서브샘플링 실험을 200회 반복 수행했습니다.\n\n"
        "그 결과가 어땠을까요? "
        "양성 비율 2.93% 조건에서 기본 GIN-0은 AP 0.0631로 무작위 수준(0.0293) 근처로 폭락했지만, "
        "크기를 결합한 GIN-size(0.6755), 요약 MLP(0.7122), 심지어 노드 수 1개만 쓴 LR(0.6121)은 여전히 강력한 순위 판별력을 유지했습니다!\n\n"
        "둘째, 오른쪽 그래프(Observation Windows Sensitivity)를 보십시오. "
        "'혹시 7일이라는 관측 창이 너무 특정한 값이라서 우연히 나온 결과는 아닐까?'라는 의문에 답하기 위해, "
        "관측 창을 1일, 3일, 7일, 14일로 다양하게 바꾸어 보았습니다.\n\n"
        "결과는 매우 일관되었습니다. 관측 기간을 1일에서 14일로 늘려도, "
        "MLP와 GIN-size 곡선은 0.94~0.97 사이의 매우 높은 성능을 흔들림 없이 평탄하게 유지했습니다. "
        "즉, 우리의 발견은 특정 관측 일수에 종속된 우연이 아니라 매우 견고한 현상입니다.",
        {
            "양성 비율 일치 서브샘플링 (Matched Prevalence Subsampling)":
                "평가 지표의 기준선(Baseline)이 서로 다른 두 집단을 비교하기 위해, 음성 표본의 수를 조절하여 양성 클래스의 비율을 인위적으로 동일하게 맞추어 평가하는 통계적 보정 기법입니다.",
            "관측 창 민감도 (Horizon Sensitivity)":
                "관측 기간(1일, 3일, 7일, 14일 등) 파라미터의 변화에 따라 모델의 성능 순위나 패턴이 어떻게 변하는지 검증하는 강건성(Robustness) 분석입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 15: 비지도 이상 탐지기(GAD)의 역설
    # -------------------------------------------------------------
    s15 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s15)
    add_header(s15, "추가 발견", "비지도 이상 탐지기(GAD)의 역설: \"비지도가 찾는 이상치는 사기가 아니다?\"", "PyGOD 대표 모델 평가 결과: 오토인코더 DOMINANT의 ROC-AUC는 0.1088로 우연(0.5)보다 훨씬 낮았습니다.")

    add_stat_card(s15, Inches(0.8), Inches(2.2), Inches(3.6), Inches(1.3), "ROC-AUC 0.1088", "DOMINANT (오토인코더)", "우연(0.5)보다 훨씬 낮음! (역방향)", CORAL, CORAL_LIGHT)
    add_stat_card(s15, Inches(4.8), Inches(2.2), Inches(3.6), Inches(1.3), "AP Lift +0.0913", "CoLA (대조 학습)", "유일하게 양의 AP 향상분 달성", TEAL, TEAL_LIGHT)
    add_stat_card(s15, Inches(8.8), Inches(2.2), Inches(3.7), Inches(1.3), "ROC-AUC 0.2047", "Isolation Forest", "점수 방향 사전 고정 엄격 평가", AMBER, AMBER_LIGHT)

    add_card(s15, Inches(0.8), Inches(3.7), Inches(11.733), Inches(3.2), "비지도 그래프 이상 탐지(GAD) 벤치마크의 치명적 교훈", TEXT_DARK)
    add_bullets_to_card(s15, Inches(1.0), Inches(4.3), Inches(11.3), Inches(2.4), [
        "DOMINANT (그래프 오토인코더)의 역설: \n • 인접 행렬과 특징을 복원하는 오토인코더는 복원 오차가 클수록 '이상치'로 판정함.\n • 그런데 아카이브 코호트에서 ROC-AUC가 **0.1088**에 불과함! (0.5가 동전 던지기).\n • 이유: 복원 오차가 크고 비전형적인 복잡한 그래프는 사기 토큰이 아니라, 수많은 사용자가 거래하는 **거대하고 활발한 정상 프로젝트**였음!",
        "사후 방향 뒤집기 금지: 결과를 본 뒤 점수 방향을 뒤집으면 성능이 오르지만, 이는 명백한 사후 조작이므로 본 연구는 사전 고정된 방향성 원칙을 엄격히 고수.",
        "CoLA (Contrastive Learning)의 상대적 선전: \n • 노드를 국소 맥락과 대조하는 CoLA는 유일하게 양의 AP lift(+0.0670 아카이브, +0.0913 7일)를 기록.\n • 그러나 초기 100개 경보 예산에서는 무작위 기대치보다 낮은 포착률을 보임.",
        "핵심 결론: **비지도 알고리즘이 수학적으로 정의하는 '구조적 비전형성(Outlier)'은 사이버 보안의 '범죄/사기(Fraud)' 레이블과 근본적으로 일치하지 않을 수 있음!**"
    ])

    set_notes(s15,
        "저희 논문의 또 다른 매우 흥미로운 기여는, 최근 그래프 학계에서 폭발적으로 연구되고 있는 '비지도 그래프 이상 탐지(Unsupervised GAD)' "
        "모델들을 실제 블록체인 사기 데이터에 들이대 보았다는 점입니다.\n\n"
        "PyGOD 라이브러리에서 가장 널리 쓰이는 세 가지 모델(DOMINANT, CoLA, OCGNN)과 전통적인 Isolation Forest를 돌렸는데, "
        "그 결과는 가히 충격적이었습니다.\n\n"
        "그래프 오토인코더 기반의 대표 모델인 DOMINANT의 ROC-AUC를 보십시오. 얼마인가요? '0.1088'입니다! "
        "ROC-AUC는 0.5가 동전 던지기 무작위 수준입니다. 0.10이라는 것은, 모델이 사기라고 높은 점수를 준 컨트랙트들이 죄다 정상 컨트랙트이고, "
        "오히려 점수가 가장 낮은 쪽에 실제 사기들이 몰려 있다는 뜻입니다.\n\n"
        "왜 이런 일이 생길까요? "
        "오토인코더는 복잡하고 연결이 많은 비전형적인 그래프를 복원하지 못해 에러를 뿜어냅니다. "
        "그런데 블록체인에서 복잡하고 다양한 그래프를 가진 녀석들은 사기 토큰이 아니라, 수만 명의 유저가 거래하는 '대형 정상 프로젝트'들입니다! "
        "반대로 사기 토큰은 몇 번 거래하고 버려졌기 때문에 그래프가 너무 단순해서 오토인코더가 기가 막히게 잘 복원해 버립니다.\n\n"
        "이것은 그래프 머신러닝 연구자들에게 매우 중요한 경종을 울립니다. "
        "'수학적으로 그래프가 특이하다(Anomaly)'는 것과 '보안 도메인에서 사기(Fraud)이다'라는 것은 완전히 다른 이야기일 수 있다는 것입니다.",
        {
            "비지도 이상 탐지 (Unsupervised Anomaly Detection)":
                "정답 레이블(사기 여부) 없이 오직 입력 데이터의 분포나 구조만을 학습하여, 평범한 데이터와 동떨어진 비전형적인 개체를 찾아내는 방식입니다.",
            "그래프 오토인코더 (Graph Autoencoder, DOMINANT)":
                "그래프의 인접 행렬(연결 구조)과 노드 특징을 압축했다가 다시 복원(Reconstruction)하는 과정에서 복원 오차가 큰 대상을 이상치로 판단하는 모델입니다.",
            "ROC-AUC":
                "무작위로 뽑은 양성 샘플이 무작위로 뽑은 음성 샘플보다 더 높은 점수를 받을 확률입니다. 0.5가 무작위 기준이며, 0.5 미만은 순위가 반대로 뒤집혀 있음을 뜻합니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 16: 운영 관점의 검증: 검토 예산과 확률 보정
    # -------------------------------------------------------------
    s16 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s16)
    add_header(s16, "실무 적용", "보안 실무를 위한 경보 예산(Alert Budget)과 확률 보정", "실무 보안팀은 매일 수만 개를 전수 조사할 수 없습니다. 상위 100개 알람의 적중률과 확률 보정을 평가합니다.")

    add_card(s16, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "1. 상위 100개 검토 예산 (Top-k Capture)", PRIMARY)
    add_bullets_to_card(s16, Inches(0.9), Inches(2.8), Inches(5.4), Inches(3.9), [
        "운영상의 현실적 제약: 현업 보안 감사관은 하루에 수백 수천 개의 스마트 컨트랙트를 모두 정밀 감사할 인력이 없음.",
        "고정 경보 예산 (Alert Budget = 100): 모델이 의심스럽다고 출력한 상위 100개 컨트랙트 중 실제 사기(양성)가 몇 개 포함되어 있는가?",
        "아카이브 코호트 (양성 107개 중): \n • 2계층 GIN: 평균 49.2개 포착\n • Summary MLP: 평균 51.0개 포착 (MLP가 더 우수!)\n • 무작위 선택 시 기대치: 단 2.9개.",
        "7일 코호트 (상위 100개 중): \n • GIN-size: 100개 전원 포착 (100.0)\n • Summary MLP: 100개 전원 포착 (100.0)\n • LightGBM: 평균 99.0개 포착."
    ])

    add_card(s16, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "2. 체인별 격차와 확률 보정 (Calibration)", TEAL)
    add_bullets_to_card(s16, Inches(6.9), Inches(2.8), Inches(5.5), Inches(3.9), [
        "체인별 성능 편차 (Multi-Chain Disparity): \n • 이더리움에서는 GNN과 MLP 모두 높은 탐지율을 기록.\n • 반면 BSC(바이낸스 스마트 체인)에서는 사기 탐지율(AP)이 크게 저하됨.\n • 체인마다 가스비, 사용자 행동 양식, 사기 수법의 복잡도가 상이하므로 통합 수치에 속지 말고 체인별 표본 수를 함께 읽어야 함.",
        "온도 스케일링 (Temperature Scaling): \n • 검증 세트만으로 단일 스칼라 $T$를 적합하여 모델의 과신(Overconfidence)을 교정.\n • GIN의 기대 보정 오차(ECE)를 0.1374에서 **0.0322**로 대폭 개선.\n • 주의: 확률 보정은 순위(AP)를 바꾸지 않으며, 보류 데이터의 NLL 손실을 항상 낮추는 것은 아님(LightGBM 0.3039 $\\rightarrow$ 0.3054)."
    ])

    set_notes(s16,
        "이제 연구를 실무 운영 관점에서 점검해 보겠습니다. "
        "현업 보안팀에게 '우리 모델 AP가 0.95입니다'라고 말하는 것은 크게 와닿지 않습니다. "
        "보안 분석가들이 하루에 정밀 감사할 수 있는 컨트랙트는 기껏해야 수십 개, 많아야 100개 안팎이기 때문입니다.\n\n"
        "그래서 저희는 '상위 100개 경보 예산(Top-100 Alert Budget)' 지표를 도입했습니다. "
        "모델이 가장 의심스럽다고 지목한 100개를 뽑았을 때, 실제 사기가 몇 개나 들어있는지를 본 것입니다.\n\n"
        "아카이브 코호트에서는 전체 사기 107개 중 MLP가 51개를 건져내어 GIN(49.2개)보다 더 많은 사기를 잡아냈습니다. "
        "7일 코호트에서는 GIN-size와 MLP 모두 상위 100개가 100% 전부 실제 사기 컨트랙트로 채워졌습니다.\n\n"
        "또한 체인별로 보았을 때 이더리움에서는 탐지가 잘 되지만, BSC에서는 탐지 성능이 크게 떨어지는 체인 간 격차(Disparity)도 발견했습니다. "
        "체인별로 수수료와 사기 패턴이 다르기 때문입니다.\n\n"
        "마지막으로 온도 스케일링(Temperature Scaling)을 적용하여, 모델이 출력하는 확률값이 실제 사기 확률과 얼마나 일치하는지(Calibration)를 교정했습니다. "
        "이로써 GIN의 기대 보정 오차(ECE)를 0.13에서 0.03으로 대폭 줄여, 실무진이 예측 확률을 신뢰할 수 있게 만들었습니다.",
        {
            "검토 예산 (Review / Alert Budget)":
                "보안 분석 인력의 한계를 고려하여, 모델이 생성한 알람 중 사람이 실제로 검토할 수 있는 최대 건수(예: 상위 1%, 상위 100개 등)를 정해두고 평가하는 실무 지표입니다.",
            "기대 보정 오차 (ECE, Expected Calibration Error)":
                "모델이 '이 컨트랙트는 90% 확률로 사기다'라고 예측했을 때, 실제로 그중 90%가 사기인지(확률의 정확도)를 구간별로 측정한 오차 지표입니다. 0에 가까울수록 정밀합니다.",
            "음의 로그 가능도 (NLL, Negative Log-Likelihood)":
                "확률 예측 모델이 실제 정답에 부여한 확률의 로그 손실값으로, 예측 확률 분포의 품질을 종합적으로 평가하는 손실 함수입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 17: [RQ3] 재사용 가능한 벤치마크 감사 체크리스트
    # -------------------------------------------------------------
    s17 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s17)
    add_header(s17, "RQ3 기여", "재사용 가능한 벤치마크 감사 체크리스트 & 의사결정 트리", "시계열 그래프 이상 탐지 연구자가 착시를 피하기 위해 반드시 거쳐야 할 4단계 프로토콜을 제안합니다.")

    # Image left
    img_tree = os.path.join(FIGURES_DIR, "validity_decision_tree-1.png")
    if os.path.exists(img_tree):
        s17.shapes.add_picture(img_tree, Inches(0.8), Inches(2.2), width=Inches(5.6))
    else:
        add_card(s17, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "Figure: Validity Decision Tree")

    # Content right
    add_card(s17, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "4단계 연구 감사 프로토콜 (Audit Protocol)", TEXT_DARK)
    add_bullets_to_card(s17, Inches(7.0), Inches(2.8), Inches(5.3), Inches(3.9), [
        "1단계 [타임스탬프 감사]: \n 각 샘플의 첫 거래 시각($f_i$)과 마지막 거래 시각($l_i$)을 명시적으로 기록하고, 관측 Cutoff($t_i$) 이후의 미래 정보 누출이 없는지 바이트 단위로 검증할 것.",
        "2단계 [양성 비율 전이 진단]: \n 정렬 기준을 바꾸었을 때 분할별 양성 비율 변화가 **5%p 이상** 발생하면, 반드시 유한 관측 창(Fixed Horizon) 코호트를 별도로 구축할 것.",
        "3단계 [크기 대조군(Count Controls) 의무화]: \n GNN의 성능을 보고할 때는 반드시 단순 노드/에지 개수 로지스틱 회귀 및 24차원 MLP/LightGBM 기준선을 동일 하이퍼파라미터 조율 예산으로 대조할 것.",
        "4단계 [운영 지표 및 다중 체인 병기]: \n 단일 AP 수치에 의존하지 말고, 상위 k개 포착률, 체인별 표본 수, 확률 보정 지표(ECE)를 논문에 투명하게 함께 공개할 것."
    ], font_size=Pt(11.5))

    set_notes(s17,
        "이제 본 논문의 최종 기여인 RQ3, '재사용 가능한 벤치마크 감사 체크리스트와 의사결정 트리'입니다.\n\n"
        "저희 연구가 단순히 '이전 벤치마크에 오류가 있었다'고 지적하는 것에 그친다면 반쪽짜리 연구일 것입니다. "
        "저희는 앞으로 우리 랩원들을 포함해 전 세계의 그래프 이상 탐지 및 시계열 머신러닝 연구자들이 "
        "동일한 착시에 빠지지 않도록 가이드해 주는 '4단계 감사 프로토콜'과 의사결정 트리(Decision Tree)를 정립했습니다.\n\n"
        "• 1단계: 타임스탬프를 명확히 기록하고 미래 정보 누출이 없는지 점검합니다.\n"
        "• 2단계: 정렬 방식을 바꿨을 때 양성 비율이 5%p 이상 요동치면, 생존자 편향이 발생한 것이므로 즉시 고정 관측 창 코호트를 만듭니다.\n"
        "• 3단계: GNN 논문을 쓸 때, 절대로 GNN끼리만 비교하지 말고 반드시 '노드/에지 개수만 쓰는 단순 모델'과 '정형 MLP'를 대조군으로 세워야 합니다.\n"
        "• 4단계: 실무적 유용성을 위해 Top-k 포착률과 보정 지표, 체인별 결과를 투명하게 보고합니다.\n\n"
        "저희는 이 모든 감사 과정을 터미널에서 한 줄의 명령어로 수행할 수 있는 CLI 도구와, "
        "논문의 모든 수치를 100% 재현할 수 있는 재현성 코드 패키지를 함께 공개합니다.",
        {
            "감사 프로토콜 (Audit Protocol)":
                "연구의 가설 설정, 데이터 분할, 베이스라인 통제, 결과 보고에 이르는 전 과정을 과학적 객관성에 부합하도록 점검하는 표준 절차입니다.",
            "의사결정 트리 (Decision Tree Protocol)":
                "데이터 특성(예: 수명 비대칭, 양성 비율 변화 등)에 따라 어떤 보정 절차나 대안 코호트를 적용해야 하는지 단계별로 명시한 가이드라인 다이어그램입니다.",
            "재현성 패키지 (Reproducibility Package)":
                "다른 연구자가 논문의 표와 그림, 통계 검정 결과를 그대로 다시 뽑아볼 수 있도록 데이터 해시, 시드, 스크립트를 하나로 묶은 공개 소프트웨어 번들입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 18: 본 연구의 한계점 (Limitations)
    # -------------------------------------------------------------
    s18 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s18)
    add_header(s18, "연구 고찰", "과학적 정직성을 위한 본 연구의 한계점 (Limitations)", "모든 훌륭한 연구는 자신의 한계를 명확히 인식하는 데서 출발합니다. 다음 4가지 한계를 투명하게 밝힙니다.")

    add_card(s18, Inches(0.8), Inches(2.2), Inches(5.6), Inches(2.3), "1. 단일 아카이브 데이터셋 기반", PRIMARY)
    add_bullets_to_card(s18, Inches(0.9), Inches(2.7), Inches(5.4), Inches(1.7), [
        "분석 대상의 한계: 본 연구의 모든 실증 결과는 공개된 GoG 다중 체인 아카이브(24,316개 컨트랙트)를 기반으로 도출됨.",
        "일반화 검증 필요: 정렬 시점에 따른 편향과 크기 효과가 다른 독립적인 시계열 블록체인 데이터셋에서도 동일하게 나타나는지 추가 검증이 필요함."
    ], font_size=Pt(11.5))

    add_card(s18, Inches(6.8), Inches(2.2), Inches(5.7), Inches(2.3), "2. 사후 레이블링(Post-hoc)의 제약", CORAL)
    add_bullets_to_card(s18, Inches(6.9), Inches(2.7), Inches(5.5), Inches(1.7), [
        "사기 발생 시점 메타데이터 부재: 데이터셋의 레이블은 사후에 부여된 범주형 레이블이며, '사기가 정확히 언제 감행되었는가'에 대한 타임스탬프가 없음.",
        "인과적 조기 경보의 한계: 따라서 7일 관측 창 내에 이미 사기 행위가 포함되어 있을 수 있으며, 사기 발생 '이전'의 완전한 사전 예측을 보장하지는 못함."
    ], font_size=Pt(11.5))

    add_card(s18, Inches(0.8), Inches(4.7), Inches(5.6), Inches(2.2), "3. 관측 수명 ≠ 경제적 수명", AMBER)
    add_bullets_to_card(s18, Inches(0.9), Inches(5.2), Inches(5.4), Inches(1.6), [
        "물리적 거래 중단과 경제적 파산의 차이: 아카이브 상에서 마지막 거래가 끝났다고 해서 반드시 해당 토큰이 공식 폐기되었음을 의미하지는 않음.",
        "단순 관측적 수명($L_i$)은 데이터 수집 범위의 중도 절단(Censoring) 규칙에 영향을 받을 수 있음."
    ], font_size=Pt(11.5))

    add_card(s18, Inches(6.8), Inches(4.7), Inches(5.7), Inches(2.2), "4. 지갑 행위자(Actor) 의존성", PURPLE)
    add_bullets_to_card(s18, Inches(6.9), Inches(5.2), Inches(5.5), Inches(1.6), [
        "동일 배포자의 다중 컨트랙트 생성: 전문 사기꾼 집단은 하나의 지갑 주소로 여러 개의 스캠 토큰을 동시 다발적으로 배포하는 경향이 있음.",
        "컨트랙트 단위 분할은 달성했으나, 상위 배포자 지갑 수준에서의 완벽한 독립성(I.I.D.)까지는 완전히 통제하지 못함."
    ], font_size=Pt(11.5))

    set_notes(s18,
        "좋은 논문, 그리고 과학적으로 정직한 연구는 자신의 연구가 가진 한계점을 솔직하고 투명하게 공개하는 것에서 완성됩니다.\n\n"
        "지도교수님과 심사위원분들께서도 항상 강조하시는 부분이 바로 이 'Limitations'입니다. "
        "저희 논문은 4가지 명확한 한계점을 기술하고 있습니다.\n\n"
        "첫째, 이번 연구는 GoG라는 단일 공개 아카이브를 깊이 파고든 연구입니다. "
        "따라서 이 결론이 다른 블록체인 사기 데이터셋에서도 완전히 똑같이 일반화되는지는 향후 추가 연구가 필요합니다.\n\n"
        "둘째, 원천 데이터셋의 레이블이 '사후(Post-hoc)'에 붙여졌다는 점입니다. "
        "사기가 몇 년 몇 월 몇 일 몇 시에 일어났는지에 대한 메타데이터가 없기 때문에, "
        "우리가 7일 동안 관측한 데이터 안에 이미 사기꾼의 탈취 행위가 포함되어 있을 수 있습니다.\n\n"
        "셋째, '관측 수명'이 곧 '경제적 수명'은 아니라는 점입니다. "
        "거래가 멈췄다고 해서 그 프로젝트가 100% 망했거나 사기라고 단정할 수는 없습니다.\n\n"
        "넷째, 행위자 간의 상호의존성입니다. "
        "한 명의 사기꾼이 여러 개의 가짜 토큰을 동시에 만들었을 때, "
        "컨트랙트 주소는 다르지만 실제로는 같은 범죄자가 조종하는 것이므로 샘플 간의 독립성(I.I.D.) 가정이 일부 흔들릴 수 있습니다.",
        {
            "사후 레이블링 (Post-hoc Labeling)":
                "사건이 다 벌어지고 난 뒤 나중에 전문가나 커뮤니티가 한꺼번에 사기 여부를 판정하여 레이블을 부여하는 방식으로, 사건 발생 시점의 정확한 타임스탬프가 누락되기 쉽습니다.",
            "중도 절단 (Censoring)":
                "데이터 수집 기간이 종료되어 그 이후에 사건이 일어났는지 알 수 없게 되는 통계학적 현상입니다.",
            "독립 항등 분포 (I.I.D., Independent and Identically Distributed)":
                "머신러닝의 가장 기본적인 통계적 가정으로, 각 데이터 샘플들이 서로 영향을 주지 않고 독립적으로 추출되었다는 전제입니다."
        }
    )

    # -------------------------------------------------------------
    # SLIDE 19: 결론 및 핵심 테이크어웨이 (Takeaway Messages)
    # -------------------------------------------------------------
    s19 = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(s19)
    add_header(s19, "결론 및 제언", "랩 세미나 마무리: 핵심 테이크어웨이 및 연구실 토론 과제", "모델을 칭찬하거나 탓하기 전에, 데이터가 어떻게 잘렸고 모델이 무엇을 보았는지를 먼저 살펴야 합니다.")

    add_card(s19, Inches(0.8), Inches(2.2), Inches(5.6), Inches(4.7), "1. 본 연구의 4대 핵심 테이크어웨이", PRIMARY)
    add_bullets_to_card(s19, Inches(0.9), Inches(2.8), Inches(5.4), Inches(3.9), [
        "1) 데이터 분할이 모델만큼 중요하다: \n 마지막 거래 정렬은 2.93%의 왜곡된 테스트 세트를 만들고, 첫 거래 7일 창은 56.16%의 현실적인 조기 스크리닝 환경을 제공합니다.",
        "2) GNN의 성능 착시를 경계하라: \n GIN의 높은 성능 중 상당 부분은 복잡한 위상 구조가 아니라 '단순한 그래프 크기(Size)' 정보에서 기인했습니다.",
        "3) 단순한 대조군의 위력: \n 단 4개의 개수만 쓰는 로지스틱 회귀나 얕은 MLP가 복잡한 딥러닝 GNN을 능가하거나 대등하게 필적했습니다.",
        "4) 건전한 벤치마킹 표준 정립: \n 타임스탬프 감사, 크기 대조군 의무화, 한정된 경보 예산을 포괄하는 4단계 감사 프로토콜을 제안했습니다."
    ], font_size=Pt(12))

    add_card(s19, Inches(6.8), Inches(2.2), Inches(5.7), Inches(4.7), "2. 우리 연구실 연구원들과의 토론 과제", TEAL)
    add_bullets_to_card(s19, Inches(6.9), Inches(2.8), Inches(5.5), Inches(3.9), [
        "토론 질문 1 [데이터 분할 점검]: \n '현재 우리 연구실에서 진행 중인 다른 그래프/시계열 프로젝트에서도, 무심코 적용한 데이터 분할 때문에 생존자 편향이나 데이터 누출이 일어나고 있지는 않은가?'",
        "토론 질문 2 [단순 기준선의 가치]: \n '우리가 개발하고 있는 고도화된 딥러닝 모델이, 혹시 노드 수나 차수 통계량 같은 단순 피처를 복잡하게 흉내 내고 있는 것은 아닌가? 단순 기준선과 대조해 보았는가?'",
        "토론 질문 3 [실무 배포 관점]: \n '실제 서비스 환경에 모델을 배포한다면, 전체 이력이 아니라 초기 유한 관측 창(Fixed Horizon) 방식을 어떻게 적용할 것인가?'",
        "감사합니다. 자유롭게 질문해 주시기 바랍니다!"
    ], font_size=Pt(12))

    set_notes(s19,
        "오늘 발표를 마무리하며 세미나의 핵심 테이크어웨이를 정리해 드리겠습니다.\n\n"
        "오늘 발표의 가장 중요한 교훈은 바로 이것입니다:\n"
        "'모델을 칭찬하거나 탓하기 전에, 데이터가 어떻게 잘렸고 모델이 실제로 무엇을 보았는지를 먼저 감사해야 한다.'\n\n"
        "1. 데이터 분할 방식 하나로 테스트 세트의 사기 비율이 2.93%에서 56.99%로 19.5배나 뒤집혔습니다. "
        "데이터 분할은 단순한 전처리가 아니라 문제 정의 그 자체입니다.\n\n"
        "2. GNN이 복잡한 위상을 학습해서 잘한 줄 알았더니, 실제로는 '노드가 몇 개냐'는 크기 정보를 읽고 있었습니다. "
        "단 4개의 개수만 넣은 로지스틱 회귀가 GNN 점수를 따라잡았습니다.\n\n"
        "3. GIN이 표 형식 모델보다 못했던 이유도, 구조를 못 배워서가 아니라 평균 풀링 과정에서 크기 정보가 지워졌기 때문이었습니다. "
        "크기를 다시 주니 점수가 0.94로 즉시 회복되었습니다.\n\n"
        "우리 랩의 석사과정 연구원분들께서도 앞으로 각자의 연구 주제(그래프 학습, 이상 탐지, 시계열 보안 등)를 발전시켜 나가실 때, "
        "복잡한 최신 딥러닝 모델을 얹기 전에 반드시 '가장 단순한 베이스라인(Count Control, 정형 MLP)'을 먼저 세우고, "
        "데이터 분할에 숨겨진 편향이 없는지 꼼꼼히 점검해 보시기를 권장드립니다.\n\n"
        "경청해 주셔서 감사합니다. 질문이나 의견이 있으시면 편하게 말씀해 주세요!",
        {
            "오컴의 면도날 (Occam's Razor)":
                "'더 적은 수의 가정이나 더 단순한 모델로 현상을 동일하게 설명할 수 있다면, 굳이 더 복잡한 설명을 채택할 필요가 없다'는 과학 철학의 기본 원칙입니다.",
            "베이스라인 (Baseline)":
                "새로 제안하는 모델의 실질적인 성능 향상을 입증하기 위해 비교의 기준점으로 삼는 단순하고 확립된 기존 알고리즘입니다.",
            "재현성 (Reproducibility)":
                "과학 연구에서 동일한 데이터와 방법론을 적용했을 때 다른 연구자도 똑같은 결론과 수치를 얻을 수 있어야 한다는 필수적 연구 윤리입니다."
        }
    )

    # Save presentation
    prs.save(OUTPUT_PPTX)
    print(f"Presentation successfully saved to: {OUTPUT_PPTX}")
    print(f"Total slides generated: {len(prs.slides)}")

if __name__ == "__main__":
    build_all_slides()
