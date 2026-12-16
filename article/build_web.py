"""Build the web version of the article from the LaTeX sources in this folder.

    python article/build_web.py            (from the repository root)

What it does:
1. compiles the PDF (xelatex + bibtex) -> web/article/Article_GPS_Spoofing_Survey_EN.pdf
2. compiles every TikZ/pgfplots/forest figure on its own and converts it to SVG
   -> web/article/fig-<label>.svg
3. converts the text to HTML with pandoc (MathML for the equations, IEEE-style
   numbered citations), numbers sections / figures / tables / equations like the PDF,
   and writes the result into article.html between the <!-- ARTICLE:... --> markers.

Needs xelatex, bibtex, pdftocairo (poppler-utils) and pandoc >= 3 on the PATH, plus the
fonts the article uses (Inter, DejaVu Sans Mono, Latin Modern Math; Lora is in fonts/).
Only needed when the article changes: the generated files are committed.
"""

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
OUT = ROOT / "web" / "article"
PAGE = ROOT / "article.html"
PDF_NAME = "Article_GPS_Spoofing_Survey_EN.pdf"
SECTIONS = sorted(SRC.glob("sec*.tex"))


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


# ---------------------------------------------------------------------------- 1. PDF
def build_pdf(tmp: Path):
    for p in SRC.iterdir():
        if p.suffix in (".tex", ".bib") or p.name == "fonts":
            (shutil.copytree if p.is_dir() else shutil.copy)(p, tmp / p.name)
    xe = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    run(xe, tmp)
    run(["bibtex", "main"], tmp)
    for _ in range(4):  # until the cross-references are stable
        run(xe, tmp)
        log = (tmp / "main.log").read_text(errors="replace")
        if "Rerun to get" not in log:
            break
    for warn in ("undefined", "Rerun to get"):
        if re.search(rf"LaTeX Warning:.*{warn}", log):
            print(f"  warning in the LaTeX log: {warn}")
    shutil.copy(tmp / "main.pdf", OUT / PDF_NAME)
    print(f"  {OUT.relative_to(ROOT) / PDF_NAME}")


# ---------------------------------------------------------------------------- 2. figures
FIG_RE = re.compile(r"\\begin\{figure\}(\[[^\]]*\])?(.*?)\\end\{figure\}", re.S)


def figure_parts(body: str):
    """Split a figure body into (drawing, caption+label)."""
    i = body.index("\\caption")
    drawing = body[:i].replace("\\centering", "").strip()
    # the adjustbox wrapper only limits the width on the page: not needed on its own
    drawing = re.sub(r"\\begin\{adjustbox\}\{[^}]*\}|\\end\{adjustbox\}", "", drawing)
    label = re.search(r"\\label\{([^}]*)\}", body).group(1)
    return drawing, body[i:], label


def build_figures(tmp: Path) -> dict:
    main = (SRC / "main.tex").read_text()
    preamble = main[: main.index("\\begin{document}")]
    preamble = preamble.replace(
        "\\documentclass[11pt,a4paper]{article}", "\\documentclass[11pt,border=4pt]{standalone}"
    )
    # page layout (margins, running headers) makes no sense for a lone picture
    preamble = re.sub(r"\\usepackage\[[^\]]*\]\{geometry\}\n", "", preamble)
    preamble = preamble.replace("\\pagestyle{fancy}", "")
    preamble = preamble.replace("Path=fonts/", f"Path={SRC.as_posix()}/fonts/")
    preamble += "\\setlength{\\textwidth}{16.2cm}\\setlength{\\linewidth}{16.2cm}\n"
    files = {}
    for sec in SECTIONS:
        for m in FIG_RE.finditer(sec.read_text()):
            drawing, _, label = figure_parts(m.group(2))
            name = "fig-" + label.split(":", 1)[1]
            tex = tmp / f"{name}.tex"
            tex.write_text(preamble + "\\begin{document}\n" + drawing + "\n\\end{document}\n")
            run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], tmp)
            run(["pdftocairo", "-svg", f"{name}.pdf", str(OUT / f"{name}.svg")], tmp)
            files[label] = f"web/article/{name}.svg"
            print(f"  web/article/{name}.svg")
    return files


# ---------------------------------------------------------------------------- 3. HTML
def latex_for_pandoc(figures: dict) -> str:
    """The article body, with each figure replaced by its SVG and a few constructs that
    pandoc does not read well rewritten."""
    out = [
        r"\newcommand{\gpssim}{\texttt{gps-sdr-sim}}",
        r"\newcommand{\kf}{\mathrm{KF}}",
        r"\newcommand{\EKF}{\mathrm{EKF}}",
    ]
    for sec in SECTIONS:
        t = sec.read_text()

        def fig(m):
            _, caption, label = figure_parts(m.group(2))
            return (
                "\\begin{figure}\n\\includegraphics{" + figures[label] + "}\n" + caption + "\\end{figure}"
            )

        t = FIG_RE.sub(fig, t)
        # pandoc drops a table whose row uses \multicolumn: spell the row out
        t = re.sub(
            r"\\multicolumn\{3\}\{@\{\}r\}\{([^}]*\})\}",
            lambda m: " & " + m.group(1) + " & ",
            t,
        )
        # bold Greek letters: \symbfit (unicode-math) for the PDF, \boldsymbol for pandoc
        t = t.replace("\\symbfit", "\\boldsymbol")
        # pandoc eats the first number of a cell in columns declared >{...}p{...}
        t = re.sub(r">\{\\raggedright\\arraybackslash\}", "", t)
        out.append(t)
    return "\n\n".join(out)


def pandoc(tex: str, tmp: Path, cite=True) -> str:
    (tmp / "body.tex").write_text(tex)
    cmd = ["pandoc", "body.tex", "-f", "latex", "-t", "html5", "--mathml", "--wrap=none"]
    if cite:
        cmd += [
            "--citeproc",
            "--bibliography",
            str(SRC / "references.bib"),
            "--csl",
            str(SRC / "ieee.csl"),
            "-M",
            "link-citations=true",
        ]
    return run(cmd, tmp)


def equation_numbers(tex: str) -> list:
    """For each display equation, in order: its (first, last) number in the PDF, and its
    label if any. equation = one number; align = one per line unless \\nonumber."""
    eqs = []
    n = 0
    for m in re.finditer(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", tex, re.S):
        body = m.group(2)
        lines = [l for l in re.split(r"\\\\", body) if l.strip()] if m.group(1) == "align" else [body]
        labels, first = {}, n + 1
        for line in lines:
            if "\\nonumber" in line:
                continue
            n += 1
            for lab in re.findall(r"\\label\{([^}]*)\}", line):
                labels[lab] = n
        eqs.append((first, n, labels))
    return eqs


def postprocess(h: str, tex: str) -> tuple:
    refs = {}  # label -> text shown by \ref

    # --- sections: 1, 1.a, (subsubsections: 1.a.1, number not shown, as in the PDF)
    h = re.sub(r'<span class="header-section-number">[^<]*</span>\s*', "", h)
    toc = []
    counters = [0, 0, 0]

    def head(m):
        level, attrs, inner = int(m.group(1)), m.group(2), m.group(3)
        hid = re.search(r'id="([^"]*)"', attrs).group(1)
        attrs = re.sub(r'\s*data-number="[^"]*"', "", attrs)
        if level == 1:
            counters[:] = [counters[0] + 1, 0, 0]
            num = str(counters[0])
        elif level == 2:
            counters[1] += 1
            counters[2] = 0
            num = f"{counters[0]}.{chr(96 + counters[1])}"
        else:
            counters[2] += 1
            num = f"{counters[0]}.{chr(96 + counters[1])}.{counters[2]}"
        refs[hid] = num
        title = re.sub(r"<[^>]+>", "", inner).strip()
        if level <= 2:
            toc.append((level, hid, num, title))
            inner = f'<span class="secno">{num}</span> {inner}'
        tag = {1: "h2", 2: "h3", 3: "h4"}[level]  # the page title is the only h1
        return f"<{tag}{attrs}>{inner}</{tag}>"

    h = re.sub(r"<h([123])([^>]*)>(.*?)</h\1>", head, h, flags=re.S)

    # --- \paragraph{...}: run-in bold title, as in the PDF
    h = re.sub(
        r'<h4 [^>]*id="([^"]*)"[^>]*>(.*?)</h4>\s*<p>',
        r'<p id="\1"><strong class="runin">\2</strong> ',
        h,
        flags=re.S,
    )

    # --- figures
    n = 0

    def figure(m):
        nonlocal n
        n += 1
        fid = m.group(1)
        refs[fid] = str(n)
        body = m.group(2)
        body = re.sub(
            r'<img src="([^"]*)"[^>]*>',
            lambda i: f'<img src="{i.group(1)}" alt="Figure {n}" loading="lazy">',
            body,
        )
        body = body.replace("<figcaption>", f'<figcaption><span class="capno">Figure {n}.</span> ', 1)
        return f'<figure id="{fid}" class="art-fig">{body}</figure>'

    h = re.sub(r'<figure id="([^"]*)">(.*?)</figure>', figure, h, flags=re.S)

    # --- tables (pandoc moves the \label to a span or drops it: number in order of captions)
    labels = re.findall(r"\\begin\{table\}.*?\\label\{([^}]*)\}", tex, re.S)
    n = 0

    def table(m):
        nonlocal n
        inner = m.group(1)
        cap = re.search(r"<caption>(.*?)</caption>", inner, re.S)
        if not cap:  # the small results table of section 8 has no caption
            return f'<div class="table-scroll"><table class="art-table">{inner}</table></div>'
        n += 1
        lab = labels[n - 1]
        refs[lab] = str(n)
        inner = inner.replace(cap.group(0), "")
        return (
            f'<figure class="art-tab" id="{lab}"><figcaption><span class="capno">Table {n}.</span> '
            f'{cap.group(1).strip()}</figcaption><div class="table-scroll"><table class="art-table">'
            f"{inner}</table></div></figure>"
        )

    h = re.sub(r"<table>(.*?)</table>", table, h, flags=re.S)

    # --- equations: show the PDF number on the right of each display equation
    eqs = iter(equation_numbers(tex))

    def equation(m):
        a, b, labels_ = next(eqs)
        no = f"({a})" if a == b else f"({a})–({b})"
        for lab, num in labels_.items():
            refs[lab] = str(num)
        eid = f' id="{next(iter(labels_))}"' if labels_ else ""
        return f'<div class="eq"{eid}>{m.group(0)}<span class="eqno">{no}</span></div>'

    h = re.sub(r'<math display="block".*?</math>', equation, h, flags=re.S)

    # --- \ref links: put the number in, point to the right place
    def ref(m):
        lab = m.group(1)
        return f'<a href="#{lab}" class="xref">{refs.get(lab, "?")}</a>'

    h = re.sub(r'<a href="#[^"]*"[^>]*data-reference="([^"]*)"[^>]*>.*?</a>', ref, h, flags=re.S)
    if "?</a>" in h:
        print("  warning: unresolved cross-reference")

    # --- bibliography
    h = re.sub(
        r'<div id="refs"',
        '<h2 id="references"><span class="secno">'
        + str(counters[0] + 1)
        + '</span> References</h2>\n<div id="refs"',
        h,
        count=1,
    )
    toc.append((1, "references", str(counters[0] + 1), "References"))

    # --- wide content scrolls sideways on phones
    h = h.replace('<div class="table-scroll"><div class="table-scroll">', '<div class="table-scroll">')
    return h, toc


def toc_html(toc) -> str:
    out, open_sub = ["<ol>"], False
    for level, hid, num, title in toc:
        if level == 1:
            if open_sub:
                out.append("</ol></li>")
                open_sub = False
            elif len(out) > 1:
                out.append("</li>")
            out.append(f'<li><a href="#{hid}"><span class="secno">{num}</span> {html.escape(title)}</a>')
        else:
            if not open_sub:
                out.append("<ol>")
                open_sub = True
            out.append(f'<li><a href="#{hid}"><span class="secno">{num}</span> {html.escape(title)}</a></li>')
    out.append("</ol></li>" if open_sub else "</li>")
    out.append("</ol>")
    return "\n".join(out)


def abstract_html(tmp: Path) -> str:
    main = (SRC / "main.tex").read_text()
    a = main.index("Abstract}\\\\[2pt]") + len("Abstract}\\\\[2pt]")
    b = main.index("\\end{tcolorbox}", a)
    tex = main[a:b].replace("\\small", "").replace("\\\\[3pt]", "\n\n")
    # one paragraph per bold lead-in, as the PDF box reads
    tex = re.sub(r"\s*\\textbf\{(\w[^}]*\.)\}", r"\n\n\\textbf{\1}", tex)
    return pandoc(tex, tmp, cite=False)


def replace_between(page: str, name: str, content: str) -> str:
    start, end = f"<!-- ARTICLE:{name}:START -->", f"<!-- ARTICLE:{name}:END -->"
    i, j = page.index(start) + len(start), page.index(end)
    return page[:i] + "\n" + content.strip() + "\n" + page[j:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        print("PDF")
        (tmp / "pdf").mkdir()
        build_pdf(tmp / "pdf")
        print("figures")
        (tmp / "fig").mkdir()
        figures = build_figures(tmp / "fig")
        print("HTML")
        (tmp / "html").mkdir()
        tex = latex_for_pandoc(figures)
        body, toc = postprocess(pandoc(tex, tmp / "html"), tex)
        abstract = abstract_html(tmp / "html")
    page = PAGE.read_text()
    page = replace_between(page, "ABSTRACT", abstract)
    page = replace_between(page, "TOC", toc_html(toc))
    page = replace_between(page, "BODY", body)
    PAGE.write_text(page)
    print(f"  {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
