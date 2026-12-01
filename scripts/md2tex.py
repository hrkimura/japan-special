import re
import sys

HEAD = r"""\documentclass[a4paper,11pt]{ltjsarticle}
\usepackage{graphicx}
\usepackage{enumitem}
\usepackage[margin=22mm]{geometry}
\usepackage[hidelinks]{hyperref}
\setlist{itemsep=1pt,topsep=3pt}
\makeatletter
\newcommand{\@maru}[1]{\ifcase#1\or ①\or ②\or ③\or ④\or ⑤\or ⑥\or ⑦\or ⑧\or ⑨\fi}
\newcommand{\maru}[1]{\expandafter\@maru\csname c@#1\endcsname}
\AddEnumerateCounter{\maru}{\@maru}{⑨}
\makeatother
\begin{document}"""
MARU = "①②③④⑤⑥⑦⑧⑨"
BEGIN = {"itemize": r"\begin{itemize}", "enumerate": r"\begin{enumerate}",
         "maru": r"\begin{enumerate}[label=\maru*]"}
END = {"itemize": r"\end{itemize}", "enumerate": r"\end{enumerate}", "maru": r"\end{enumerate}"}


def inline(t):
    t = t.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("#", r"\#")
    t = re.sub(r"p<0\.05", r"$p<0.05$", t)
    t = re.sub(r"\bp =", r"$p$ =", t)
    return t


def list_item(l):
    """リストの行なら (種類, 本文)、そうでなければ None。「- ① 本文」はnoteでは箇条書きのまま読め、
    TeXでは丸数字の番号付きリストにする。"""
    if m := re.match(r"^- [%s] (.*)" % MARU, l):
        return "maru", m.group(1)
    if m := re.match(r"^- (.*)", l):
        return "itemize", m.group(1)
    if m := re.match(r"^\d+\. (.*)", l):
        return "enumerate", m.group(1)
    return None


def figure(alt, path):
    # 縦長や正方形に近い図は高さ0.42だと文字が読めない大きさになるので、ページの大半を使わせる
    from PIL import Image
    w, h = Image.open(path).size
    hmax = "0.8" if h > 0.75 * w else "0.42"
    return (r"\begin{figure}[htbp]\centering\includegraphics[width=0.95\textwidth,height=%s\textheight,"
            r"keepaspectratio]{%s}\par\small %s\end{figure}" % (hmax, path, inline(alt)))


def convert(lines):
    out, env = [HEAD], None
    for l in lines:
        item = list_item(l)
        if env and (item is None or item[0] != env):
            out.append(END[env])
            env = None
        if item:
            if env is None:
                env = item[0]
                out.append(BEGIN[env])
            out.append(r"\item " + inline(item[1]))
        elif l.startswith("# "):
            out.append(r"\begin{center}{\LARGE\bfseries %s}\end{center}" % inline(l[2:]))
        elif l.startswith("### "):
            out.append(r"\subsection*{%s}" % inline(l[4:]))
        elif l.startswith("## "):
            out.append(r"\section*{%s}" % inline(l[3:]))
        elif l.startswith("> "):
            out.append(r"\begin{quote}%s\end{quote}" % inline(l[2:]))
        elif m := re.match(r"!\[([^\]]*)\]\(([^)]*)\)", l):
            out.append(figure(m.group(1), m.group(2)))
        else:
            out.append(inline(l))
    if env:
        out.append(END[env])
    out.append(r"\end{document}")
    return "\n".join(out)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    open(dst, "w").write(convert(open(src).read().split("\n")))
