"""PDF -> clean text, page by page, in human reading order.

What is wrong with Sound.pdf, and what this file does about it:
  two columns                  -> sort blocks by column, with full-width blocks as dividers
  bold text printed 5 times    -> drop repeated lines
  headers, footers             -> noise filter
  page numbers                 -> dropped only in the page margins (a blanket '1-3 digits' filter also
                                  deletes real data: the speeds of helium, air and oxygen in Table 11.1)
  captions in mid-sentence     -> collected separately, added back at the end of their section
  page 11 is a copy of page 10 -> skip pages whose text was already seen
  practice-question boxes      -> dropped: they look like the user's question but hold no answer
"""

import re

import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|S?OUND|C ?hapter|Q|[•.,])$")
PAGE_NUMBER = re.compile(r"^\d{1,3}$")
CAPTION = re.compile(r"^\s*Fig\.? ?\d+\.\d+ ?:")
QUESTION_BOX = re.compile(r"^Q?uestions?\b", re.M)
NUMBERED = re.compile(r"^(\d{1,2}\.|\([a-z]\))\s")
SUMMARY = re.compile(r"^What\s+you have\s+learnt\s*$")
EXERCISES = re.compile(r"^Exercises\s*$", re.M | re.I)
NEW_CHAPTER = re.compile(r"^\d{1,2}\.1\s+[A-Z]", re.M)


def _fix_fractions(text: str) -> str:
    """Stacked fractions come out as separate lines ('= 1 / v / T'). Put them back on one line."""
    flat = text.split()
    letters = [t for t in flat if t.isalpha() or t == "λ"]
    if "=" in flat and "1" in flat and len(letters) == 2 and len(flat) <= 5:
        return f"{letters[0]} = 1/{letters[1]}."
    return re.sub(r"= *([^\W\d_]) *\n *([^\W\d_]) *(?=\n|$)", r"= \1/\2", text)


def _clean_lines(text: str, margin: bool = False) -> list[str]:
    raw = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    raw = [ln for ln in raw if ln and not NOISE.match(ln) and not (margin and PAGE_NUMBER.match(ln))]
    out = []
    for i, ln in enumerate(raw):
        nxt = raw[i + 1] if i + 1 < len(raw) else ""
        # 'Fig. 11.7:' five times, the last one followed by the caption: keep only the last
        if ln == nxt or (ln.startswith("Fig") and nxt.startswith(ln)):
            continue
        out.append(re.sub(r"^Activity _+\s*", "Activity ", ln))
    return out


def _reading_order(blocks, mid):
    """Left column then right column. A block crossing the middle ends the columns above it."""
    ordered, band = [], []

    def flush():
        band.sort(key=lambda b: (b[0] >= mid - 20, round(b[1]), b[0]))
        ordered.extend(band)
        band.clear()

    for b in sorted(blocks, key=lambda b: (round(b[1]), b[0])):
        if (b[0] < mid - 20 and b[2] > mid + 20) or SUMMARY.match(b[4]):
            flush()
            ordered.append(b)
        else:
            band.append(b)
    flush()
    return ordered


def extract_pages(pdf_path: str, drop_questions: bool = True) -> list[dict]:
    """Return [{"page": int, "lines": [str], "captions": [str]}]. Raises ValueError if the PDF is unusable."""
    try:
        doc = pymupdf.open(pdf_path, filetype="pdf")
    except Exception as e:
        raise ValueError("This file could not be opened as a PDF.") from e
    if doc.needs_pass:
        raise ValueError("This PDF is password protected.")

    pages, seen = [], set()
    in_exercises = False
    for number, page in enumerate(doc, start=1):
        full = page.get_text()
        if full.strip() and full in seen:
            continue
        seen.add(full)

        height = page.rect.height

        def in_margin(b):
            return b[1] > height * 0.9 or b[1] < height * 0.08

        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and _clean_lines(b[4], in_margin(b))]
        lines, captions, in_box, last_caption = [], [], False, None
        for b in _reading_order(blocks, page.rect.width / 2):
            text = b[4]
            # a caption, or the second line of one that has not ended yet
            goes_on = last_caption and 0 <= b[1] - last_caption[3] < 6 and not captions[-1].endswith(".")
            if CAPTION.match(text) or goes_on:
                caption = " ".join(_clean_lines(text))
                if goes_on:
                    captions[-1] += " " + caption
                else:
                    captions.append(caption)
                last_caption = b
                continue
            last_caption = None
            if drop_questions:
                if in_exercises:
                    if not NEW_CHAPTER.search(text):
                        continue
                    in_exercises = False
                if EXERCISES.search(text):
                    in_exercises = True
                    continue
                if QUESTION_BOX.match(text.strip()):
                    in_box = True
                    continue
                if in_box:
                    if NUMBERED.match(text.strip()) or re.match(r"^Q\b", text.strip()):
                        continue
                    in_box = False
            if SUMMARY.match(text):
                lines.append("## Chapter Summary")
                continue
            lines += _clean_lines(_fix_fractions(text), in_margin(b))
        # the two halves of a fraction can also sit in separate blocks: '= λ' then 'T'
        lines = _fix_fractions("\n".join(lines)).split("\n")
        if any(lines):
            pages.append({"page": number, "lines": lines, "captions": captions})
    doc.close()

    if sum(len(ln) for p in pages for ln in p["lines"]) < 200:
        raise ValueError("No readable text found. Scanned PDFs are not supported (no OCR).")
    return pages
