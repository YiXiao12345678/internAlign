import io

import pytest

pytest.importorskip("docx")
pytest.importorskip("pypdf")

import docx

from backend.resume_parser import (
    ResumeParseError,
    clean_text,
    detect_section,
    extract_text_from_bytes,
    split_sections,
)


# Builds a DOCX file in memory
def _docx_bytes(paragraphs, table_rows=()):
    document = docx.Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for i, row in enumerate(table_rows):
            for j, cell in enumerate(row):
                table.cell(i, j).text = cell
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# Tests that clean text normalises whitespace and bullets
def test_clean_text_normalises_whitespace_and_bullets():
    raw = "Skills\r\nPython\u00a0 and   Java\r\n\r\n\r\n\r\n\u25cf Built a tool\n\u2022 Wrote tests\t\t"
    assert clean_text(raw) == "Skills\nPython and Java\n\n• Built a tool\n• Wrote tests"


# Tests that clean text does not change words
def test_clean_text_does_not_change_words():
    assert clean_text("  C++, C#, Node.js  ") == "C++, C#, Node.js"


# Tests that headings are recognised
@pytest.mark.parametrize(
    "line, section",
    [
        ("SKILLS", "skills"),
        ("Technical Skills:", "skills"),
        ("Professional Experience", "experience"),
        ("Internships", "experience"),
        ("Academic Projects", "projects"),
        ("Education", "education"),
        ("Hackathons", "activities"),
        ("Summary", "summary"),
        ("  skills  ", "skills"),
    ],
)
def test_headings_are_recognised(line, section):
    assert detect_section(line) == section


# Tests that normal lines are not headings
@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "I have strong skills in Python",
        "Experience building REST APIs with Flask",
        "Skills " + "x" * 50,
    ],
)
def test_normal_lines_are_not_headings(line):
    assert detect_section(line) is None


# Tests that split sections groups lines under their heading
def test_split_sections_groups_lines_under_their_heading():
    text = "Sam Student\nsam@example.com\n\nSKILLS\nPython, Java\nEXPERIENCE\n• Built a tool\n• Wrote tests"
    assert split_sections(text) == {
        "header": ["Sam Student", "sam@example.com"],
        "skills": ["Python, Java"],
        "experience": ["• Built a tool", "• Wrote tests"],
    }


# Tests that split sections drops empty sections and keeps unknown headings inline
def test_split_sections_drops_empty_sections_and_keeps_unknown_headings_inline():
    text = "SKILLS\nEDUCATION\nBS Computer Science\nCERTIFICATIONS\nAWS Cloud Practitioner"
    assert split_sections(text) == {"education": ["BS Computer Science", "CERTIFICATIONS", "AWS Cloud Practitioner"]}


# Tests that txt is decoded even with bad bytes
def test_txt_is_decoded_even_with_bad_bytes():
    data = b"Sam Student\nSKILLS\nPython, Java, SQL \xff\xfe and more text here"
    text = extract_text_from_bytes(data, "resume.txt")
    assert "Python, Java, SQL" in text


# Tests that extension check is case insensitive
def test_extension_check_is_case_insensitive():
    data = b"Sam Student\nSKILLS\nPython, Java, SQL and plenty more words here"
    assert "Python" in extract_text_from_bytes(data, "RESUME.TXT")


# Tests that errors have messages that are safe to show users
@pytest.mark.parametrize(
    "data, name, message",
    [
        (b"x" * 100, "resume.exe", "Unsupported file type"),
        (b"x" * 100, "resume", "Unsupported file type"),
        (b"", "resume.txt", "empty"),
        (b"short", "resume.txt", "No readable text"),
        (b"not a zip", "resume.docx", "DOCX"),
        (b"not a pdf", "resume.pdf", "PDF"),
    ],
)
def test_errors_have_messages_that_are_safe_to_show_users(data, name, message):
    with pytest.raises(ResumeParseError, match=message):
        extract_text_from_bytes(data, name)


# Tests that docx text and tables are both read
def test_docx_text_and_tables_are_both_read():
    data = _docx_bytes(
        ["Sam Student", "EXPERIENCE", "Built a Python tool that validates RF test logs."],
        table_rows=[["Languages", "Python, Go"]],
    )
    text = extract_text_from_bytes(data, "resume.docx")
    assert "Built a Python tool that validates RF test logs." in text
    assert "Languages | Python, Go" in text


# Tests that docx merged table cells are not repeated
def test_docx_merged_table_cells_are_not_repeated():
    document = docx.Document()
    document.add_paragraph("Sam Student, Computer Science, San Jose State University")
    table = document.add_table(rows=1, cols=2)
    merged = table.cell(0, 0).merge(table.cell(0, 1))
    merged.text = "Python and Java"
    buffer = io.BytesIO()
    document.save(buffer)
    text = extract_text_from_bytes(buffer.getvalue(), "resume.docx")
    assert text.count("Python and Java") == 1


# Tests that pdf without a text layer explains what to do
def test_pdf_without_a_text_layer_explains_what_to_do():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(ResumeParseError, match="scanned image"):
        extract_text_from_bytes(buffer.getvalue(), "resume.pdf")
