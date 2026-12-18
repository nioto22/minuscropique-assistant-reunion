"""Markdown minutes -> HTML (pandoc) -> PDF (headless Chrome or Chromium).

After proofreading the .md by hand: `python -m reunion.export "CR du 14-03-2026.md"`.
"""

import base64
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from string import Template

from reunion.errors import ReunionError

# REUNION_CHROME, else the first of these found. Only the macOS path has been tried.
CHROMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
           "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
           "/Applications/Chromium.app/Contents/MacOS/Chromium",
           r"C:\Program Files\Google\Chrome\Application\chrome.exe")
TIMEOUT_S = 120
# The minutes are partly model output: to_html escapes raw HTML, and the policy blocks remote images.
PAGE = Template("""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>$title</title>
<style>
  @page { size: A4; margin: 20mm; }
  * { box-sizing: border-box; }
  body { font: 11pt/1.55 Georgia, "Times New Roman", serif; color: #1a1a1a; max-width: 170mm;
         margin: 0 auto; position: relative; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .logo { position: absolute; top: 0; left: 50%; width: 70mm; transform: translateX(-50%); opacity: .1; z-index: -1; }
  h1 { font-size: 25pt; line-height: 1.2; text-align: center; margin: 12mm 0 0; padding-bottom: 4mm;
       border-bottom: 2px solid #3a8fc2; }
  h2 { font-size: 15pt; font-style: italic; text-align: center; margin: 6mm 0 10mm; }
  h3 { font-size: 13pt; text-decoration: underline; margin: 8mm 0 3mm; break-after: avoid; }
  h4 { font-size: 11pt; color: #333; margin: 5mm 0 2mm; break-after: avoid; }
  p { margin: 0 0 2.5mm; text-align: justify; hyphens: auto; }
  ul, ol { margin: 0 0 3mm; padding-left: 8mm; }
  li { margin-bottom: 1.5mm; }
  hr { border: 0; border-top: 1px solid #ccc; margin: 6mm 0; }
  table { width: 100%; border-collapse: collapse; margin: 3mm 0; font-size: 10.5pt; break-inside: avoid; }
  th, td { padding: 2mm 3mm; border-bottom: 1px solid #e5e5e5; text-align: left; }
  th { background: #f5f9fd; border-bottom: 2px solid #3a8fc2; }
  blockquote { margin: 3mm 0; padding: 2mm 4mm; border-left: 3px solid #aaa; background: #fafafa; }
</style>
</head>
<body>
$logo$body
</body>
</html>
""")


def _run(command: list[str], tool: str, **options) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=TIMEOUT_S, **options).stdout
    except FileNotFoundError:
        raise ReunionError(f"{tool} est introuvable : l'installer pour l'export HTML et PDF.") from None
    except (OSError, subprocess.SubprocessError) as error:
        raise ReunionError(f"{tool} a échoué ({type(error).__name__}).") from None


def _logo() -> str:
    """The watermark, from REUNION_LOGO (a PNG); embedded, so the HTML stays a single file."""
    path = os.environ.get("REUNION_LOGO")
    if not path:
        return ""
    try:
        data = base64.b64encode(Path(path).expanduser().read_bytes()).decode()
    except OSError:
        raise ReunionError(f"Logo introuvable (REUNION_LOGO) : {path}") from None
    return f'<img class="logo" alt="" src="data:image/png;base64,{data}">\n'


def _for_pandoc(text: str) -> str:
    """No raw HTML, and the blank lines models forget: without them `---` turns the paragraph
    above into a title, and a table is read as text."""
    text = text.replace("<", "&lt;")
    text = re.sub(r"(?<=\S)\n(?=-{3,}[ \t]*$)", "\n\n", text, flags=re.MULTILINE)
    return re.sub(r"^([^|\n]*\S[^|\n]*)\n(?=\|.*\n\|[ \t:|-]+$)", r"\1\n\n", text, flags=re.MULTILINE)


def to_html(markdown: Path) -> Path:
    """Write the .html next to the .md."""
    body = _run(["pandoc", "-f", "gfm", "-t", "html"], "pandoc",
                input=_for_pandoc(markdown.read_text(encoding="utf-8")))
    page = markdown.with_suffix(".html")
    page.write_text(PAGE.substitute(title=html.escape(markdown.stem), logo=_logo(), body=body),
                    encoding="utf-8")
    return page


def chrome() -> str:
    """The browser that prints the PDF."""
    for name in filter(None, (os.environ.get("REUNION_CHROME"), *CHROMES)):
        if path := shutil.which(name) or (name if os.path.isfile(name) else None):
            return path
    raise ReunionError("Google Chrome ou Chromium est introuvable : l'installer, ou donner son chemin "
                       "dans REUNION_CHROME, pour l'export PDF.")


def to_pdf(page: Path) -> Path:
    """Write the .pdf next to the .html."""
    pdf = page.with_suffix(".pdf")
    pdf.unlink(missing_ok=True)  # an old PDF must not pass for the new one
    # Its own profile: Chrome may already be open on the user's.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        _run([chrome(), "--headless", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}",
              "--no-pdf-header-footer", f"--print-to-pdf={pdf.resolve()}", page.resolve().as_uri()], "Google Chrome")
    if not pdf.is_file():
        raise ReunionError("Google Chrome n'a pas écrit le PDF.")
    return pdf


def main() -> int:
    if len(sys.argv) != 2 or not sys.argv[1].endswith(".md") or not Path(sys.argv[1]).is_file():
        print('Usage : python -m reunion.export "compte-rendu.md"', file=sys.stderr)
        return 2
    try:
        page = to_html(Path(sys.argv[1]))
        print(page, to_pdf(page), sep="\n")
    except ReunionError as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
