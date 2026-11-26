"""Render BRIEF.md with the original A4 layout. Requires Markdown and Chrome."""

import os
from pathlib import Path
import subprocess
import tempfile

import markdown

CSS = """
@page { size:A4; margin:15mm 19mm 14mm; @bottom-right { content: counter(page) " / " counter(pages); font:9pt Arial; color:#546471; } }
* { box-sizing:border-box; }
body { margin:0; font:10.8pt/1.42 Arial, sans-serif; color:#142533; }
h1 { font-size:30pt; letter-spacing:-.8pt; line-height:1; margin:0 0 7pt; }
h2 { color:#12645c; font-size:14pt; line-height:1.15; margin:14pt 0 6pt; break-after:avoid; }
p { margin:0 0 6pt; orphans:2; widows:2; }
.subtitle { color:#12645c; border-bottom:1pt solid #12645c; margin:0 0 10pt; padding-bottom:8pt; }
.running { break-before:page; color:#12645c; font-size:9pt; font-weight:700; letter-spacing:1pt; padding-bottom:7pt; border-bottom:1pt solid #12645c; }
table { width:100%; border-collapse:collapse; margin:9pt 0 10pt; break-inside:avoid; font-size:10pt; }
th,td { border-bottom:1px solid #cedadd; padding:6pt 7pt; text-align:right; }
th { color:#fff; background:#185d56; }
td:first-child, th:first-child { text-align:left; }
tr:nth-child(odd) td { background:#eef5f3; }
code { font-size:.94em; }
.results { font-size:10.2pt; line-height:1.35; }
.results h2 { margin-top:10pt; }
.results table { margin:6pt 0 7pt; }
.results th, .results td { padding-top:3pt; padding-bottom:3pt; }
"""


def main():
    docs = Path(__file__).resolve().parent
    chrome = os.environ.get(
        "BRIEF_CHROME",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
    body = markdown.markdown((docs / "BRIEF.md").read_text(), extensions=["tables"])
    body = body.replace(
        "<h2>What we tried and dropped</h2>",
        '<section class="results"><div class="running">CAN IT PLAY DOOM? / TECHNICAL BRIEF</div>'
        '<h2>What we tried and dropped</h2>',
        1,
    ).replace("<p>", '<p class="subtitle">', 1)
    html = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<title>Can It Play DOOM? Technical Brief</title>'
        f'<base href="{docs.as_uri()}/"><style>{CSS}</style></head>'
        f'<body>{body}</section></body></html>'
    )
    with tempfile.TemporaryDirectory(prefix="doom-brief-") as work:
        work = Path(work)
        source = work / "brief.html"
        source.write_text(html)
        output = work / "brief.pdf"
        subprocess.run(
            [
                chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--user-data-dir={work / 'chrome'}", f"--print-to-pdf={output}", source.as_uri(),
            ],
            check=True,
        )
        if not output.read_bytes().startswith(b"%PDF-"):
            raise ValueError("Chrome did not produce a PDF")
        (docs / "BRIEF.pdf").write_bytes(output.read_bytes())


if __name__ == "__main__":
    main()
