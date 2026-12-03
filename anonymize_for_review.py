"""
Build an anonymized copy of the repo for double-blind review, as a zip.

    uv run python anonymize_for_review.py                 # -> release/payo-bench-anonymous.zip
    uv run python anonymize_for_review.py --out x.zip

It exports the committed tree (`git archive HEAD`, so no history and no uncommitted files), then replaces:
- team ids from `03-evaluation/config.toml [roster]` with a1, a2, ... in alphabetical order of the real ids, so
  every ordering in the analysis (e.g. annotator pairs) stays the same and the results reproduce unchanged;
- capitalized first names with A1, A2, ...; author names from LICENSE and CITATION.cff with "Anonymous Authors";
- the GitHub owner (from `git remote get-url origin`) and local home paths.

No names are written in this file: everything is read from the repo. The script leaves itself out of the copy. It
refuses to write the zip if any name is still found afterwards. Commit first: only HEAD is exported.
"""

import argparse
import io
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SELF = Path(__file__).name
NAME = "payo-bench"
ANON_URL = f"https://anonymous.4open.science/r/{NAME}"
TEXT_SUFFIXES = {".md", ".csv", ".toml", ".ipynb", ".py", ".json", ".cff", ".txt", ".example", ".lock", ""}
CODE_SUFFIXES = {".py", ".ipynb", ".json", ".lock"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def roster_ids() -> list[str]:
    roster = tomllib.loads((ROOT / "03-evaluation" / "config.toml").read_text(encoding="utf-8"))["roster"]
    ids = set()
    for value in roster.values():
        ids |= {value} if isinstance(value, str) else set(value)
    return sorted(i.strip().lower() for i in ids if i.strip())


def author_names() -> list[str]:
    names = re.findall(r'^\s*-\s*name:\s*"([^"]+)"', (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M)
    names += re.findall(r"Copyright \(c\) \d{4}\s+(.+)", (ROOT / "LICENSE").read_text(encoding="utf-8"))
    return sorted({n.strip() for n in names if n.strip()}, key=len, reverse=True)


def github_owner() -> str | None:
    match = re.search(r"github\.com[:/]([^/]+)/", git("remote", "get-url", "origin"))
    return match.group(1) if match else None


def is_common_word(person: str, tree: Path) -> bool:
    """An id that also occurs as an ordinary word in code (e.g. a function name) is only replaced in safe spots."""
    pattern = re.compile(rf"\b{re.escape(person)}\b")
    return any(pattern.search(p.read_text(encoding="utf-8", errors="ignore")) for p in tree.rglob("*.py"))


class Anonymizer:
    def __init__(self, tree: Path) -> None:
        ids = roster_ids()
        self.ids = {person: f"a{n}" for n, person in enumerate(ids, start=1)}
        self.common = {p for p in ids if is_common_word(p, tree)}
        self.rare = [p for p in ids if p not in self.common]
        self.authors = author_names()
        self.owner = github_owner()
        alt = "|".join(map(re.escape, ids))
        self.pair = re.compile(rf"\b({alt})\+({alt})\b")
        self.quoted = re.compile(rf"([\"`])({alt})\1")
        self.cell = re.compile(rf"(?<![^,])({alt})(?![^,])")

    def _pairs(self, text: str) -> str:
        return self.pair.sub(lambda m: f"{self.ids[m.group(1)]}+{self.ids[m.group(2)]}", text)

    def _names(self, text: str) -> str:
        for name in self.authors:
            text = text.replace(name, "Anonymous Authors")
        for person in self.rare:
            text = re.sub(rf"\b{re.escape(person)}\b", self.ids[person], text)
            text = re.sub(rf"\b{re.escape(person.capitalize())}\b", self.ids[person].upper(), text)
        for person in self.common:  # only where it can only be a person: a table cell, or after "by:"
            cap, new = re.escape(person.capitalize()), self.ids[person].upper()
            text = re.sub(rf"\| {cap}(?= +\|)", f"| {new}", text)
            text = re.sub(rf"(by:\s*){cap}\b", rf"\g<1>{new}", text)
        if self.owner:
            text = re.sub(rf"https://github\.com/{re.escape(self.owner)}/{NAME}(\.git)?", ANON_URL, text)
            text = text.replace(f"{self.owner}/{NAME}", f"anonymous/{NAME}")
        return re.sub(r"/(Users|home)/[^/\s\"']+/", "/home/anonymous/", text)

    def csv(self, text: str) -> str:
        lines = text.split("\n")
        body = [self._names(self.cell.sub(lambda m: self.ids[m.group(1)], self._pairs(line))) for line in lines[1:]]
        return "\n".join([lines[0], *body])  # the header holds column names (e.g. "max"), never people

    def text(self, text: str, code: bool) -> str:
        text = self._pairs(text)
        if not code:
            text = self.quoted.sub(lambda m: m.group(1) + self.ids[m.group(2)] + m.group(1), text)
        return self._names(text)

    def leftovers(self, text: str, code: bool = False) -> list[str]:
        terms = [*self.authors, *self.rare, *(p.capitalize() for p in self.rare)]
        terms += [self.owner] if self.owner else []
        found = [t for t in terms if re.search(rf"\b{re.escape(t)}\b", text, re.I)]
        for person in self.common:
            cap = re.escape(person.capitalize())
            if (not code and self.quoted.search(text)) or re.search(rf"\| {cap}(?= +\|)|by:\s*{cap}\b", text):
                found.append(person)
        if re.search(r"/(Users|home)/(?!anonymous/)[^/\s\"']+/", text):
            found.append("home path")
        return found


def export(tree: Path) -> None:
    archive = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tree, filter="data")
    (tree / SELF).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "release" / f"{NAME}-anonymous.zip")
    args = parser.parse_args()
    if git("status", "--porcelain"):
        print("Note: uncommitted changes are not included (only HEAD is exported).")

    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / NAME
        export(tree)
        anon = Anonymizer(tree)
        problems = []
        for path in sorted(p for p in tree.rglob("*") if p.is_file()):
            if path.suffix not in TEXT_SUFFIXES:
                if anon.leftovers(path.read_bytes().decode("latin-1"), code=True):
                    problems.append(f"{path.relative_to(tree)} (binary)")
                continue
            original = path.read_text(encoding="utf-8")
            new = anon.csv(original) if path.suffix == ".csv" else anon.text(original, path.suffix in CODE_SUFFIXES)
            if new != original:
                path.write_text(new, encoding="utf-8")
            found = anon.leftovers(new, path.suffix in CODE_SUFFIXES)
            if found:
                problems.append(f"{path.relative_to(tree)}: {', '.join(found)}")
        if problems:
            sys.exit("Stopped, names left (no zip written):\n  " + "\n  ".join(problems))

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(p for p in tree.rglob("*") if p.is_file()):
                zf.write(path, Path(NAME) / path.relative_to(tree))
    print(f"Wrote {args.out} (team ids → {', '.join(anon.ids.values())}). Not uploaded anywhere.")


if __name__ == "__main__":
    main()
