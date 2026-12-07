#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated quality verification for TDS_R325_Presentation.pptx."""

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

PPTX_PATH = "/mnt/d/_Work/goat_bank/dlg_gnn/projects/tds/papers/submission_325/korean/TDS_R325_Presentation.pptx"
FORBIDDEN = ["석사과정생", "석사과정", "석사"]
RAW_LEAKS = ["**", "\\rightarrow", "\\text{", "\\log", "$"]

MAX_W_EMU = Inches(13.333)
MAX_H_EMU = Inches(7.05)

prs = Presentation(PPTX_PATH)
total_slides = len(prs.slides)
print(f"Total Slides: {total_slides}")
assert total_slides == 19 and total_slides <= 20, f"Unexpected slide count: {total_slides}"

errors = []
pic_count = 0

for idx, slide in enumerate(prs.slides, 1):
    notes = slide.notes_slide.notes_text_frame.text if slide.notes_slide else ""
    if "【발표 대본 및 진행 가이드】" not in notes:
        errors.append(f"Slide {idx}: missing script header in notes")
    if "【핵심 용어 해설】" not in notes:
        errors.append(f"Slide {idx}: missing glossary header in notes")

    all_texts = [notes]
    slide_pics = 0
    for shape in slide.shapes:
        if shape.has_text_frame:
            all_texts.append(shape.text_frame.text)
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            slide_pics += 1
            pic_count += 1
            l, t, w, h = shape.left, shape.top, shape.width, shape.height
            if l < 0 or t < 0 or (l + w) > MAX_W_EMU or (t + h) > MAX_H_EMU:
                errors.append(
                    f"Slide {idx}: picture out of bounds "
                    f"(l={l/914400:.2f}, t={t/914400:.2f}, r={(l+w)/914400:.2f}, b={(t+h)/914400:.2f})"
                )

    combined = "\n".join(all_texts)
    for word in FORBIDDEN:
        if word in combined:
            errors.append(f"Slide {idx}: found forbidden word '{word}'")
    for leak in RAW_LEAKS:
        if leak in combined:
            errors.append(f"Slide {idx}: found raw formatting leak '{leak}'")

    print(
        f"Slide {idx:02d}: shapes={len(slide.shapes):2d}, pics={slide_pics}, "
        f"notes_len={len(notes):4d}, checks={'PASS' if not any(f'Slide {idx}:' in e for e in errors) else 'FAIL'}"
    )

print(f"Total embedded pictures verified: {pic_count}")
if errors:
    print("VERIFICATION FAILED:")
    for e in errors:
        print(" -", e)
    raise SystemExit(1)
else:
    print("ALL VERIFICATION CHECKS PASSED!")
