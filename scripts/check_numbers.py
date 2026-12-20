"""List numbers in the README, the project page and the paper that the report does not contain.

The report's numbers come from result files (paper/generated/*.tex, written by
scripts/paper_assets.py). Every other document should repeat them, not compute its
own. This expands the report's number macros, collects every decimal and percentage
it states, and prints the numbers of each other document that are not among them, so
that a person can check each one. A number can be missing for a good reason (a
published value, a count written in words in the report), so this is a list to read,
not a test.

    uv run python scripts/check_numbers.py
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"(?<![\w.])-?\d+\.\d+|\d+(?:\.\d+)?\s?\\?%")


def macros(text: str) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", text))


def expand(text: str, table: dict[str, str]) -> str:
    for name in sorted(table, key=len, reverse=True):
        text = re.sub(rf"\\{name}(?![A-Za-z])", lambda _m, v=table[name]: v, text)
    return text


def numbers(text: str) -> set[str]:
    out = set()
    for raw in NUMBER.findall(text):
        token = raw.replace("\\", "").replace(" ", "")
        out.add(token)
        if token.endswith("%"):
            out.add(token[:-1])  # 75.3% and 75.3 are the same number
    return out


def main() -> None:
    generated = ROOT / "paper" / "generated"
    table = macros((generated / "numbers.tex").read_text())
    report = expand((ROOT / "paper" / "report.tex").read_text(), table)
    report += "".join(expand(p.read_text(), table) for p in generated.glob("*.tex"))
    known = numbers(report)
    known |= {k.lstrip("-") for k in known}
    for doc in ("README.md", "site/index.html", "paper/main.tex"):
        text = (ROOT / doc).read_text()
        if doc.endswith(".tex"):
            text = expand(text, table)
        missing = sorted(
            t
            for t in numbers(text)
            if t.lstrip("-").rstrip("%") not in known and t.lstrip("-") not in known
        )
        print(f"{doc}: {len(missing)} numbers not in the report")
        for token in missing:
            line = next((ln.strip() for ln in text.splitlines() if token.rstrip("%") in ln), "")
            print(f"  {token:>10}  {line[:110]}")


if __name__ == "__main__":
    main()
