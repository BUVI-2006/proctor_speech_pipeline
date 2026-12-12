import re
import sys
from pathlib import Path

import pymupdf
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
PARTS = ["front.html", "quad_a.html", "quad_themes.html", "quad_b.html", "quad_c.html", "complex_a.html", "complex_b.html", "complex_c.html", "end.html"]

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>JEE Main 2026 - Quadratic Equations &amp; Complex Numbers</title>
<link rel="stylesheet" href="styles.css">
<link rel="stylesheet" href="../katex/katex.min.css">
<script defer src="../katex/katex.min.js"></script>
<script defer src="../katex/contrib/auto-render.min.js"></script>
</head>
<body>
"""

TAIL = """
<script>
window.addEventListener('load', function () {
  renderMathInElement(document.body, {
    delimiters: [
      {left: '\\\\(', right: '\\\\)', display: false},
      {left: '\\\\[', right: '\\\\]', display: true}
    ],
    throwOnError: false,
    strict: false,
    trust: false
  });
  var pages = document.querySelectorAll('.page');
  var total = pages.length;
  pages.forEach(function (p, i) {
    var folio = p.getAttribute('data-folio') || '';
    p.querySelectorAll('.pn').forEach(function (e) {
      e.textContent = String(i + 1).padStart(2, '0') + ' / ' + total;
    });
  });
  document.fonts.ready.then(function () { window.__ready = true; });
});
</script>
</body>
</html>
"""


def build_html():
    chunks = []
    for name in PARTS:
        p = ROOT / name
        if p.exists():
            chunks.append(p.read_text(encoding="utf-8"))
            chunks.append("\n")
    html = HEAD + "\n".join(chunks) + TAIL
    out = ROOT / "workbook.html"
    out.write_text(html, encoding="utf-8")
    return out


def render_pdf(html_path):
    a4_path = ROOT / "workbook_A4.pdf"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1000, "height": 1400})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(html_path.resolve().as_uri())
        page.wait_for_function("window.__ready === true", timeout=120000)
        info = page.evaluate("""() => {
            const pages = [...document.querySelectorAll('.page')];
            const over = pages.filter(p => p.scrollHeight > p.clientHeight + 1)
                              .map(p => ({folio: p.dataset.folio, scroll: p.scrollHeight, client: p.clientHeight,
                                          h2: (p.querySelector('h2') ? p.querySelector('h2').innerText.slice(0,60) : '')}));
            const bad = [...document.querySelectorAll('.katex-error')].map(e => e.textContent.slice(0,80));
            return {total: pages.length, over, bad, errs: %s};
        }""" % ("[]",))
        print("pages:", info["total"])
        print("katex errors:", len(info["bad"]))
        for b in info["bad"][:10]:
            print("  KERR:", b)
        if info["over"]:
            print("OVERFLOW:", len(info["over"]))
            for o in info["over"]:
                print("  ", o)
        else:
            print("no overflow")
        if errors:
            print("console errors:", errors[:5])
        page.pdf(path=str(a4_path), prefer_css_page_size=True, print_background=True)
        browser.close()
    return a4_path


def impose(a4_path):
    src = pymupdf.open(a4_path)
    n = src.page_count
    assert n % 4 == 0, f"page count {n} is not a multiple of 4"
    W, H = 1190.551, 1683.780
    scale = 0.965
    pw, ph = 595.276 * scale, 841.890 * scale
    gapx = (W - 2 * pw) / 3
    gapy = (H - 2 * ph) / 3
    out = pymupdf.open()
    for s in range(0, n, 4):
        page = out.new_page(width=W, height=H)
        for j in range(4):
            i = s + j
            if i >= n:
                break
            col, row = j % 2, j // 2
            x0 = gapx + col * (pw + gapx)
            y0 = gapy + row * (ph + gapy)
            page.show_pdf_page(pymupdf.Rect(x0, y0, x0 + pw, y0 + ph), src, i)

    out.set_metadata({
        "title": "JEE Main 2026 - Quadratic Equations & Complex Numbers (Expanded Workbook)",
        "author": "JEE Mathematics Workbook",
        "subject": "Concept compression, PYQ pattern mapping, three-level practice, 2021-2025 vault",
        "keywords": "JEE Main, quadratic equations, complex numbers, PYQ, formula sheet, 2026",
        "creator": "Concept-to-Question Workbook",
    })

    # Bookmarks: one per workbook page, grouped by part.
    toc = []
    for i in range(n):
        if i == 0:
            toc.append([1, "01 · Cover — Quadratic Equations & Complex Numbers", 1])
            continue
        if i == n - 1:
            toc.append([1, "36 · Back cover — Condition first", i // 4 + 1])
            continue
        text = src[i].get_text("text").split("\n")
        heads = [t.strip() for t in text if t.strip()]
        title = None
        for t in heads[:8]:
            if len(t) > 3 and not t.isupper():
                title = t
                break
        toc.append([1, f"{i+1:02d} · {title or 'Page'}", i // 4 + 1])
    out.set_toc(toc)

    a2_path = ROOT.parent / "JEE_Main_Quadratic_Complex_Workbook_2026_4up_A2.pdf"
    out.save(a2_path, garbage=4, deflate=True)
    out.close()
    return a2_path


if __name__ == "__main__":
    html = build_html()
    a4 = render_pdf(html)
    print("A4:", a4, a4.stat().st_size)
    if "--impose" in sys.argv:
        a2 = impose(a4)
        print("A2:", a2, a2.stat().st_size)
