# -*- coding: utf-8 -*-
"""把论文 tex 转成中文 Word 阅读版：清洗 LaTeX 后交 pandoc 转 docx。

用法::

    python code/scripts/export_docx.py

输出::

    _paper/FedCARE_中文论文_<日期>.docx

说明：TikZ/pgfplots 图无法在 docx 中还原，脚本保留图题文字；表格、公式与交叉引用会保留。
"""
from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "_paper"


def load_tex() -> str:
    return (PAPER / "ICU_v3_2026-10-25.tex").read_text(encoding="utf-8")


def build_body(t: str) -> str:
    body = t[t.find(r"\begin{document}") + len(r"\begin{document}"):t.find(r"\end{document}")]

    def fig_repl(m: re.Match) -> str:
        cap = re.search(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(0))
        return ("\\caption{" + cap.group(1) + "}\n\n") if cap else ""

    body = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", fig_repl, body, flags=re.S)
    body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", body, flags=re.S)
    body = re.sub(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", lambda m: m.group(1), body, flags=re.S)
    body = re.sub(r"\\begin\{keywords\}(.*?)\\end\{keywords\}",
                  lambda m: "\\par\\noindent 关键词：" + m.group(1).replace("\\sep", "；") + "\\par", body, flags=re.S)
    body = body.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
    body = re.sub(r"\\begin\{table\}\[[^\]]*\]", lambda m: "\\begin{table}", body)
    body = body.replace("\\begin{tabular*}", "\\begin{tabular}").replace("\\end{tabular*}", "\\end{tabular}")
    body = body.replace("\\toprule", "\\hline").replace("\\midrule", "\\hline").replace("\\bottomrule", "\\hline")
    body = re.sub(r"\\cite[tp]?\{([^}]*)\}", r"[\1]", body)
    return body


def number_refs(body: str) -> str:
    labels: dict[str, str] = {}
    sec = [0, 0, 0]
    for m in re.finditer(r"\\(section|subsection|subsubsection)\{([^}]*)\}", body):
        kind = m.group(1)
        if kind == "section":
            sec = [sec[0] + 1, 0, 0]
        elif kind == "subsection":
            sec = [sec[0], sec[1] + 1, 0]
        else:
            sec = [sec[0], sec[1], sec[2] + 1]
        n = f"{sec[0]}.{sec[1]}.{sec[2]}" if sec[2] else (f"{sec[0]}.{sec[1]}" if sec[1] else f"{sec[0]}")
        lab = re.search(r"\\label\{([^}]*)\}", body[m.end():m.end() + 400])
        if lab:
            labels.setdefault(lab.group(1), n)

    tab_n = 0
    for m in re.finditer(r"\\begin\{table\}", body):
        tab_n += 1
        seg = body[m.end():body.find("\\end{table}", m.end())]
        lab = re.search(r"\\label\{([^}]*)\}", seg)
        if lab:
            labels[lab.group(1)] = str(tab_n)
    fig_n = 0
    for m in re.finditer(r"\\begin\{figure\}", body):
        fig_n += 1
        end = body.find("\\end{figure}", m.end())
        lab = re.search(r"\\label\{([^}]*)\}", body[m.end():end])
        if lab:
            labels[lab.group(1)] = str(fig_n)

    body = re.sub(r"表\s*\\ref\{([^}]*)\}", lambda m: "表" + labels.get(m.group(1), "?"), body)
    body = re.sub(r"图\s*\\ref\{([^}]*)\}", lambda m: "图" + labels.get(m.group(1), "?"), body)
    body = re.sub(r"第\s*\\ref\{([^}]*)\}\s*节", lambda m: "第" + labels.get(m.group(1), "?") + "节", body)
    body = re.sub(r"\\(?:ref|eqref|autoref)\{([^}]*)\}", lambda m: labels.get(m.group(1), m.group(1)), body)
    return re.sub(r"\\label\{[^}]*\}", "", body)


def cleanup(body: str) -> str:
    body = body.replace("\\par", "\n\n").replace("\\noindent", "").replace("\\smallskip", "")
    body = re.sub(r"\\vspace\*?\{[^}]*\}", "", body)
    body = body.replace("\\centering", "")
    body = re.sub(r"\\footnotesize|\\scriptsize|\\small|\\tiny", "", body)
    body = re.sub(r"\\texttt\{([^{}]*)\}", r"\1", body)
    body = re.sub(r"\\sep", "；", body)
    body = re.sub(r"\\shortauthors\{[^}]*\}|\\shorttitle\{[^}]*\}|\\tnotetext\[[^\]]*\]\{[^}]*\}|\\fntext\[[^\]]*\]\{[^}]*\}", "", body)
    return body


def fix_tabular(line: str) -> str:
    s = line.strip()
    if not s.startswith("\\begin{tabular"):
        return line
    s = s.replace("{\\tblwidth}", "")
    j = s.find("{", s.find("tabular"))
    if j < 0:
        return s
    depth = 0
    k = j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    spec = s[j + 1:k].replace("@{}", "")
    for a, b in (("L", "l"), ("C", "c"), ("R", "r")):
        spec = spec.replace(a, b)
    return "\\begin{tabular}{" + spec + "}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    t = load_tex()
    body = cleanup(number_refs(build_body(t)))
    body = "\n".join(fix_tabular(l) for l in body.splitlines())
    body = body.replace("\\timesbatch", "\\times batch")
    title = re.search(r"\\title\s*\[mode\s*=\s*title\]\{(.*?)\}\s*\n", t, re.S)
    title_text = title.group(1).replace("\\\\", "：") if title else "FedCARE"
    sanitized = "---\ntitle: \"" + title_text.replace('"', '\\"') + "\"\n---\n\n" + body
    tmp = PAPER / "_pandoc_中文论文.tex"
    tmp.write_text(sanitized, encoding="utf-8")
    out = PAPER / f"FedCARE_中文论文_{datetime.now().strftime('%Y-%m-%d')}.docx"
    subprocess.run(["pandoc", str(tmp), "-f", "latex", "-t", "docx", "-o", str(out)], check=False)
    tmp.unlink(missing_ok=True)
    print("导出:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())