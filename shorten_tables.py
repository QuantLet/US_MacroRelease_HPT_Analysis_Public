"""Apply the three publication table layouts to freshly generated LaTeX."""
import re
from pathlib import Path


def apply(folder: Path):
    path = folder / "annual.tex"
    full = path.read_text()
    by_year = {}
    for year, series, dates, ca, cr, ea, er in re.findall(
        r"^(\d{4}) & (\w+) & (\d+) & (\d+) & (\d+) & (\d+) & (\d+)", full, re.M
    ):
        by_year.setdefault(year, {})[series] = [dates, f"{ca}/{cr}", f"{ea}/{er}"]
    if not by_year:
        raise ValueError(f"No annual rows in {path}")
    header = r""" & \multicolumn{3}{c}{ISM Manufacturing} & \multicolumn{3}{c}{ISM Services} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Year & Dates & CME & Eurex & Dates & CME & Eurex \\
\midrule
"""
    rows = [
        " & ".join([year, *series["Manufacturing"], *series["Services"]]) + r" \\"
        for year, series in by_year.items()
    ]
    note = r"""\tabnote{Dates counts scheduled releases observed at both venues. Each venue entry gives active dates / execution records in \((0,10\,\us]\) after release. A date is active if it has at least one execution in that interval.}
\end{table}
"""
    preamble = full[:full.index("Year &")].replace("{llrrrrr}", "{lrrrrrr}")
    footer = full[full.index(r"\bottomrule"):full.index(r"\tabnote")]
    path.write_text(preamble + header + "\n".join(rows) + "\n" + footer + note)

    path = folder / "continuation.tex"
    lines = path.read_text().splitlines(keepends=True)
    omitted = [line for line in lines if line.startswith(("Eurex & Equity index", "Eurex & Government bond"))]
    if len(omitted) != 8 or any(r"\textemdash" not in line for line in omitted):
        raise ValueError("Unexpected Eurex price-continuation rows")
    full = "".join(line for line in lines if line not in omitted)
    note = "A dash indicates insufficient date coverage or price variation."
    path.write_text(full.replace(note, note + " At Eurex, neither product group meets the minimum of 15 distinct training dates under either anchor or cutoff. The pooled Eurex rows report coverage for each specification."))

    path = folder / "modes.tex"
    lines = path.read_text().splitlines(keepends=True)
    full = "".join(line for line in lines if not re.match(r"^(Eurex|CME).* & Train & ", line))
    path.write_text(full.replace("for empirical profiles.", "for the empirical profiles on held-out releases (Test)."))
