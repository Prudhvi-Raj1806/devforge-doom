"""Render DECK.md to a 16:9 PDF with headless Chrome.

Run with Python 3. Set DECK_CHROME if Chrome is in a custom location.
The deck uses headings, paragraphs, bullets, images and HTML diagrams.
Speaker notes stay in the Markdown.
"""

from html import escape
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


CSS = """
@page { size: 13.333333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font: 29px/1.36 Arial, sans-serif; color: #142a39;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.slide { width: 1280px; height: 720px; padding: 62px 76px 60px;
         background: #fbfcfc; border-top: 8px solid #08786f;
         position: relative; break-after: page; }
.slide:last-child { break-after: auto; }
h1 { font-size: 59px; line-height: 1.04; letter-spacing: -1.9px; margin: 0 0 43px; }
h3 { font-size: 29px; color: #08685f; margin: 0 0 15px; }
p { margin: 0 0 20px; }
ul { margin: 0; padding-left: 36px; }
li { margin: 0 0 28px; padding-left: 5px; }
li::marker { color: #08786f; }
strong, b { font-weight: 700; }
footer { position: absolute; right: 76px; bottom: 24px;
         font: 16px/1 Arial, sans-serif; color: #506675; }
.cover, .close { display: flex; flex-direction: column; justify-content: center; }
.cover h1, .close h1 { font-size: 104px; letter-spacing: -5px; margin-bottom: 23px; }
.cover p { margin: 0 0 24px; }
.cover p:nth-of-type(1) { color: #076b62; font-size: 25px; order: -1; }
.cover p:nth-of-type(2) { font-size: 42px; max-width: 870px; line-height: 1.18; }
.cover p:nth-of-type(3), .close p { font-size: 27px; color: #506675; }
.columns { display: grid; grid-template-columns: 1fr 1fr; gap: 65px; margin-top: 78px; }
.columns > div { border-top: 3px solid #098078; padding: 18px 0 0; }
.columns p { max-width: 500px; }
.flow { display: grid; grid-template-columns: 1fr 36px 1fr 36px 1fr 36px 1fr;
        margin-top: 83px; align-items: start; }
.flow > div { padding: 15px 10px 0 0; border-top: 3px solid #098078; }
.flow strong { font-size: 26px; }
.flow p { font-size: 23px; color: #405d6c; margin-top: 12px; }
.flow > span { color: #08786f; text-align: center; padding-top: 14px; }
.critic { display: flex; gap: 27px; align-items: baseline; margin-top: 30px;
          border-top: 1px solid #b8cecd; padding: 15px 0 0; font-size: 24px; }
.critic b { color: #08685f; }
.split { display: grid; grid-template-columns: 315px minmax(0, 1fr); gap: 27px; align-items: center; }
.split img { height: 452px; }
.split ul { font-size: 25px; padding-left: 27px; }
.split li { margin-bottom: 21px; }
img { display: block; width: 100%; object-fit: contain; }
.chart { padding: 24px 44px 54px; text-align: center; }
.chart h1 { position: absolute; width: 1px; height: 1px; overflow: hidden;
            clip-path: inset(50%); white-space: nowrap; }
.chart img { height: 600px; }
.chart:has(p) img { height: 555px; }
.chart p { font-size: 25px; margin-top: 12px; }
mark { color: #08685f; background: #e0efeb; border-radius: 4px;
       padding: 3px 6px; font: bold 16px Arial, sans-serif; vertical-align: 2px; }
"""


def inline(line):
    line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escape(line))
    return line.replace("", "<mark></mark>")


def render_slide(section, number, total, folder):
    title, content = section.split("\n", 1)
    body, notes = content.split("\n### Speaker notes\n", 1)
    if not body.strip() or not notes.strip():
        raise ValueError(f"Slide {number} needs content and notes")

    parts = []
    in_list = False
    has_chart = False
    for line in body.splitlines():
        if not line:
            continue
        if line.startswith("- "):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{inline(line[2:])}</li>")
            continue
        if in_list:
            parts.append("</ul>")
            in_list = False
        picture = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", line)
        if picture:
            label, name = picture.groups()
            asset = (folder / name).resolve(strict=True)
            parts.append(f'<img src="{asset.as_uri()}" alt="{escape(label)}">')
            has_chart = not body.lstrip().startswith("<div")
        elif line.startswith(("<div", "</div>")):
            parts.append(line)
        else:
            parts.append(f"<p>{inline(line)}</p>")
    if in_list:
        parts.append("</ul>")

    layout = {1: "cover", total: "close"}.get(number, "chart" if has_chart else "")
    return (
        f'<section class="slide {layout}"><h1>{escape(title)}</h1>'
        f'{"".join(parts)}<footer>{number} / {total}</footer></section>'
    )


def main():
    folder = Path(__file__).resolve().parent
    sections = re.split(r"^## ", (folder / "DECK.md").read_text(), flags=re.MULTILINE)[1:]
    if not 10 <= len(sections) <= 12:
        raise ValueError("Expected 10–12 slide sections")
    slides = "".join(
        render_slide(section, number, len(sections), folder)
        for number, section in enumerate(sections, 1)
    )
    chrome = (
        os.environ.get("DECK_CHROME") or os.environ.get("BRIEF_CHROME")
        or shutil.which("google-chrome") or shutil.which("chromium")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    with tempfile.TemporaryDirectory(prefix="doom-deck-") as directory:
        work = Path(directory)
        source, output = work / "deck.html", work / "deck.pdf"
        source.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<title>Can It Play DOOM?</title><style>{CSS}</style><body>{slides}</body></html>'
        )
        subprocess.run(
            [chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
             f"--user-data-dir={work / 'chrome'}", f"--print-to-pdf={output}", source.as_uri()],
            check=True,
            timeout=60,
        )
        pdf = output.read_bytes()
        if not pdf.startswith(b"%PDF-") or len(re.findall(rb"/Type\s*/Page\b", pdf)) != len(sections):
            raise ValueError(f"Chrome did not produce a {len(sections)}-page PDF")
        (folder / "DECK.pdf").write_bytes(pdf)


if __name__ == "__main__":
    main()
