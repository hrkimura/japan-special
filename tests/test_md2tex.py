from scripts import md2tex as M


def body(lines):
    t = M.convert(lines)
    assert t.startswith(M.HEAD + "\n")
    return t[len(M.HEAD) + 1:].split("\n")


def test_list_item():
    assert M.list_item("- ① 本文") == ("maru", "本文")
    assert M.list_item("- 本文") == ("itemize", "本文")
    assert M.list_item("- ①本文") == ("itemize", "①本文")
    assert M.list_item("12. 本文") == ("enumerate", "本文")
    assert M.list_item("本文") is None and M.list_item("-本文") is None and M.list_item("1.本文") is None


def test_inline():
    assert M.inline("50% & a_b #1") == r"50\% \& a\_b \#1"
    assert M.inline("p<0.05、p = 0.1、gap = 1") == r"$p<0.05$、$p$ = 0.1、gap = 1"


def test_convert_lists_switch_and_close():
    got = body(["- ① a", "- ② b", "- c", "1. d", "x", "- e"])
    assert got == [r"\begin{enumerate}[label=\maru*]", r"\item a", r"\item b", r"\end{enumerate}",
                    r"\begin{itemize}", r"\item c", r"\end{itemize}", r"\begin{enumerate}", r"\item d",
                    r"\end{enumerate}", "x", r"\begin{itemize}", r"\item e", r"\end{itemize}", r"\end{document}"]


def test_convert_headings():
    got = body(["# T", "## S", "### U", "> q"])[:-1]
    assert got == [r"\begin{center}{\LARGE\bfseries T}\end{center}", r"\section*{S}", r"\subsection*{U}",
                    r"\begin{quote}q\end{quote}"]
    assert M.convert([]).startswith(M.HEAD)


def test_figure(tmp_path):
    from PIL import Image
    for name, size, hmax in [("wide.png", (100, 75), "0.42"), ("tall.png", (100, 76), "0.8")]:
        p = tmp_path / name
        Image.new("RGB", size).save(p)
        got = body([f"![図_1: a]({p})"])[0]
        assert got == (r"\begin{figure}[htbp]\centering\includegraphics[width=0.95\textwidth,height=%s\textheight,"
                       r"keepaspectratio]{%s}\par\small 図\_1: a\end{figure}" % (hmax, p))
