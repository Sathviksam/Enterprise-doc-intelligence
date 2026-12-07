"""Tests for: sections in chunks, Word/PowerPoint/Excel/OCR loaders, follow-ups, streaming."""
import pytest
from langchain_core.documents import Document

from conftest import FakeEmbeddings, FakeLLM, OverlapReranker
from docintel import loaders
from docintel.chunking import split_documents
from docintel.config import Settings
from docintel.generation import GenerationError, condense_question
from docintel.loaders import load_file
from docintel.meta import context_header, location
from docintel.pipeline import DocIntel


def doc(text, source="policy.md", **meta):
    return Document(page_content=text, metadata={"source": source, **meta})


# ---------- sections and chunk headers ----------
def test_markdown_headings_become_section_paths_and_headers():
    text = "# Policy\n\nIntro text.\n\n## Leave\n\nTwenty four days.\n\n### Carry-over\n\nFive days."
    chunks = split_documents([doc(text)], 800, 100)
    sections = [c.metadata.get("section") for c in chunks]
    assert sections == ["Policy", "Policy > Leave", "Policy > Leave > Carry-over"]
    assert chunks[2].page_content.startswith("[policy.md > Policy > Leave > Carry-over]\n")
    assert len({c.metadata["chunk_id"] for c in chunks}) == 3


def test_hash_lines_inside_code_blocks_are_not_headings():
    text = "# Setup\n\n```\n# not a heading\nrun it\n```\n\nDone."
    assert len(split_documents([doc(text)], 800, 100)) == 1


def test_all_caps_lines_are_sections_in_plain_text():
    text = "Intro line.\n\nERROR CODES\nERR-1 means bad.\n\nDATA REFRESH\nEvery hour."
    chunks = split_documents([doc(text, "faq.txt")], 800, 100)
    assert [c.metadata.get("section") for c in chunks] == [None, "Error Codes", "Data Refresh"]


def test_header_text_is_searchable(tmp_path):
    settings = Settings(index_dir=tmp_path / "i", data_dir=tmp_path / "d", min_rerank_score=0.5)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "p.md").write_text("# Handbook\n\n## Carry-over\n\nUnused days move to next year.\n\n"
                                         "## Sick leave\n\nTen days a year.")
    app = DocIntel(settings, FakeEmbeddings(), OverlapReranker(), FakeLLM())
    app.ingest()
    top = app.retrieve("carry-over rules", "keyword", k=1)[0][0]
    assert top.metadata["section"].endswith("Carry-over")      # found through the header, not the body


def test_location_labels():
    assert location({"source": "a.pdf", "page": 3}) == "page 3"
    assert location({"source": "a.pptx", "page": 2}) == "slide 2"
    assert location({"source": "a.xlsx", "sheet": "Sales", "rows": "2-26"}) == "sheet Sales, rows 2-26"
    assert location({"source": "a.pdf", "page": 1, "ocr": True}) == "page 1 (OCR)"
    assert location({"source": "a.md"}) == ""
    assert context_header({"source": "a.pdf", "page": 4}) == "[a.pdf, page 4]"


# ---------- new file types ----------
def test_docx_headings_tables_and_sections(tmp_path):
    from docx import Document as Word

    word = Word()
    word.add_heading("Travel Policy", 1)
    word.add_heading("Approvals", 2)
    word.add_paragraph("Expenses above 25000 rupees need director approval.")
    table = word.add_table(rows=2, cols=2)
    for (r, c), value in {(0, 0): "Item", (0, 1): "Limit", (1, 0): "Meals", (1, 1): "1500 per day"}.items():
        table.cell(r, c).text = value
    path = tmp_path / "travel.docx"
    word.save(path)

    docs = load_file(path, "travel.docx")
    assert "# Travel Policy" in docs[0].page_content and "Item | Limit" in docs[0].page_content
    chunks = split_documents(docs, 800, 100)
    assert any(c.metadata.get("section") == "Travel Policy > Approvals" for c in chunks)


def test_pptx_one_document_per_slide_with_notes(tmp_path):
    from pptx import Presentation

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Refund process"
    slide.placeholders[1].text = "Refunds take 5 days"
    slide.notes_slide.notes_text_frame.text = "Mention the fee"
    path = tmp_path / "deck.pptx"
    deck.save(path)

    docs = load_file(path, "deck.pptx")
    assert len(docs) == 1 and docs[0].metadata["page"] == 1
    text = docs[0].page_content
    assert text.startswith("# Refund process") and "Refunds take 5 days" in text
    assert "Speaker notes: Mention the fee" in text
    assert split_documents(docs, 800, 100)[0].metadata["section"] == "Refund process"


def test_xlsx_rows_are_grouped_with_column_names(tmp_path):
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.title = "Sales"
    sheet.append(["Name", "Region", "Revenue"])
    for i in range(60):
        sheet.append([f"Rep{i}", "North" if i % 2 else "South", i * 10])
    path = tmp_path / "sales.xlsx"
    book.save(path)

    docs = load_file(path, "sales.xlsx")
    assert [d.metadata["rows"] for d in docs] == ["2-26", "27-51", "52-61"]
    assert docs[0].page_content.splitlines()[0] == "Name: Rep0 | Region: South | Revenue: 0"
    assert docs[2].metadata["sheet"] == "Sales"
    chunks = split_documents(docs, 2000, 100)
    assert chunks[1].page_content.startswith("[sales.xlsx, sheet Sales, rows 27-51]")


def make_scanned_pdf(path):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1200, 400), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=46)
    draw.text((40, 60), "Refund policy: customers may return", font=font, fill="black")
    draw.text((40, 160), "items within 30 days of purchase.", font=font, fill="black")
    image.save(path)           # a PDF that contains only a picture, like a scan


def test_scanned_pdf_is_read_with_ocr(tmp_path):
    pytest.importorskip("rapidocr_onnxruntime")
    pytest.importorskip("pypdfium2")
    path = tmp_path / "scan.pdf"
    make_scanned_pdf(path)
    docs = load_file(path, "scan.pdf")
    assert len(docs) == 1 and docs[0].metadata["ocr"] is True
    assert "refund" in docs[0].page_content.lower() and "30 days" in docs[0].page_content


def test_scanned_pdf_without_ocr_gives_install_hint(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.setattr(loaders, "ocr_available", lambda: False)
    monkeypatch.setattr("docintel.pipeline.ocr_available", lambda: False)
    path = tmp_path / "scan.pdf"
    make_scanned_pdf(path)
    app = DocIntel(Settings(index_dir=tmp_path / "i", data_dir=tmp_path / "d"), FakeEmbeddings())
    with pytest.raises(ValueError, match="requirements-ocr.txt"):
        app.add_file(path)


# ---------- follow-up questions ----------
@pytest.fixture
def leave_app(tmp_path):
    data = tmp_path / "d"
    data.mkdir()
    (data / "leave.md").write_text(
        "# Leave\n\n## Annual leave\n\nEmployees get 24 days of paid annual leave.\n\n"
        "## Sick leave\n\nEmployees get 10 days of paid sick leave per year.")
    settings = Settings(index_dir=tmp_path / "i", data_dir=data, min_rerank_score=1.0)
    llm = FakeLLM(["How many days of sick leave do employees get?", "Employees get 10 days of sick leave [1]."])
    app = DocIntel(settings, FakeEmbeddings(), OverlapReranker(), llm)
    app.ingest()
    return app


HISTORY = [{"role": "user", "content": "How many days of annual leave?"},
           {"role": "assistant", "content": "Employees get 24 days [1]."}]


def test_follow_up_is_rewritten_before_searching(leave_app):
    answer = leave_app.ask("and what about sick leave?", HISTORY)
    assert answer.question == "and what about sick leave?"
    assert answer.standalone_question == "How many days of sick leave do employees get?"
    assert "sick leave" in answer.sources[0]["text"].lower()      # retrieval used the rewritten question
    assert leave_app.llm.calls == 2                                # one rewrite + one answer
    assert answer.cited == [1]


def test_first_question_makes_no_rewrite_call(leave_app):
    leave_app._llm = FakeLLM("Employees get 24 days [1].")
    answer = leave_app.ask("How many days of annual leave do employees get?")
    assert leave_app.llm.calls == 1 and answer.standalone_question == answer.question


def test_failed_rewrite_falls_back_to_original_question():
    class Broken:
        def invoke(self, messages):
            raise RuntimeError("boom")

    assert condense_question(Broken(), "and sick leave?", HISTORY) == "and sick leave?"


def test_silly_rewrite_is_ignored():
    assert condense_question(FakeLLM("x" * 500), "q?", HISTORY) == "q?"
    assert condense_question(FakeLLM('"Short question?"\nExtra line'), "q?", HISTORY) == "Short question?"


# ---------- streaming ----------
def test_ask_stream_yields_tokens_then_done(leave_app):
    leave_app._llm = FakeLLM("Employees get 24 days of leave [1].")
    events = list(leave_app.ask_stream("How many days of annual leave do employees get?"))
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "done" and set(kinds[:-1]) == {"token"} and len(kinds) > 3
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Employees get 24 days of leave [1]."
    assert events[-1]["answer"].cited == [1]


def test_ask_stream_announces_rewrite_for_follow_ups(leave_app):
    kinds = [e["type"] for e in leave_app.ask_stream("and what about sick leave?", HISTORY)]
    assert kinds[0] == "rewrite" and kinds[-1] == "done"


def test_ask_stream_refuses_without_calling_the_model(tmp_path):
    from conftest import FixedReranker

    data = tmp_path / "d"
    data.mkdir()
    (data / "a.md").write_text("# A\n\nSome text about leave.")
    llm = FakeLLM()
    app = DocIntel(Settings(index_dir=tmp_path / "i", data_dir=data), FakeEmbeddings(),
                   FixedReranker(-10.0), llm)
    app.ingest()
    events = list(app.ask_stream("capital of France?"))
    assert [e["type"] for e in events] == ["done"] and not events[0]["answer"].answered
    assert llm.calls == 0


def test_stream_errors_become_helpful_messages(leave_app):
    class Broken:
        def invoke(self, messages):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

        def stream(self, messages):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    leave_app._llm = Broken()
    with pytest.raises(GenerationError, match="rate limit"):
        list(leave_app.ask_stream("How many days of annual leave do employees get?"))
