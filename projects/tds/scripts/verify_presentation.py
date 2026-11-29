from pptx import Presentation

prs = Presentation("/mnt/d/_Work/goat_bank/dlg_gnn/projects/tds/papers/submission_324/TDS_R324_Lab_Meeting.pptx")
print(f"Total Slides: {len(prs.slides)}")
for i, slide in enumerate(prs.slides, 1):
    notes = slide.notes_slide.notes_text_frame.text if slide.notes_slide else ""
    has_script = "【발표 대본 및 진행 가이드" in notes
    has_glossary = "【석사과정 눈높이 핵심 용어 해설" in notes
    # Extract title
    title = ""
    for shape in slide.shapes:
        if shape.has_text_frame:
            for p in shape.text_frame.paragraphs:
                if p.text and len(p.text.strip()) > 0:
                    title = p.text.strip().replace("\n", " ")
                    break
            if title:
                break
    print(f"Slide {i:02d}: shapes={len(slide.shapes):2d}, notes_len={len(notes):4d}, script={has_script}, glossary={has_glossary} | Title: {title[:40]}")
