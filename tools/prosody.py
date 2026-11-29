#!/usr/bin/env python3
"""
Measure what can be measured about lyrics on paper: syllables, stress, end rhymes.

  .venv/bin/python tools/prosody.py --lyrics projects/<slug>/creative/lyrics.json

English only (CMU pronouncing dictionary). Words the dictionary does not know are counted by
spelling and listed as guessed. The numbers are evidence for the writer and the critic, not a
verdict: whether a line sits on the beat is only settled by hearing it sung.
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import statistics
from pathlib import Path

# One-syllable words that are normally sung weak.
WEAK_WORDS = frozenset("""
a an the and or but nor so yet if as at by for from in of on to up with than that
i me my you your he him his she her it its we us our they them their
am is are was were be been do does did has have had can could will would shall should may might must
this these those there here who whom which what when where why how not no
i'm i'll i've i'd you're you'll you've he's she's it's we're we'll they're they'll that's there's
""".split())

LENGTH_SPREAD = 3  # syllables a line may differ from its section's median before it is flagged


@functools.lru_cache(maxsize=1)
def _dictionary() -> dict:
    import cmudict
    return cmudict.dict()


def _guess_syllables(word: str) -> int:
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if n > 1 and word.endswith("e") and not word.endswith(("le", "ee", "ie", "ye")):
        n -= 1
    return max(1, n)


def word_phones(word: str) -> tuple[list[str], bool]:
    """Phones of one word and whether they were guessed from the spelling."""
    w = word.lower().strip("'")
    d = _dictionary()
    if w.endswith("."):  # "a." is the letter's name; any other full stop is punctuation
        w = w if len(w) == 2 and w in d else w[:-1]
    for form in (w, w.replace("'", ""), w + "g" if w.endswith("in") else None):
        if form and form in d:
            return list(d[form][0]), False
    if w.isdigit():
        return ["?1"] * len(w), True
    n = _guess_syllables(w)
    tail = re.search(r"[aeiouy]+[^aeiouy]*e?$", w)
    last = "~" + (tail.group(0) if tail else w)
    # stress the first syllable of a guessed word; the last pseudo-vowel carries the spelling tail
    return [(last if i == n - 1 else "?") + ("1" if i == 0 else "0") for i in range(n)], True


def _is_vowel(phone: str) -> bool:
    return phone[-1].isdigit()


def analyze_line(text: str) -> dict:
    # spelled-out letters ("T-R-A") are sung by their names
    spelled = re.sub(r"\b[A-Z](?:-[A-Z])+\b", lambda m: " ".join(c + "." for c in m.group(0).split("-")), text)
    words = re.findall(r"[A-Za-z0-9']+\.?", re.sub(r"[-‐-―/]", " ", spelled))
    phones: list[str] = []
    stress: list[str] = []
    guessed: list[str] = []
    for n, word in enumerate(words):
        ph, was_guessed = word_phones(word)
        if was_guessed:
            guessed.append(word)
        vowels = [p for p in ph if _is_vowel(p)]
        if len(vowels) == 1:
            # "a." (a letter name) stays stressed, and so does the word a line ends on: it carries the rhyme
            weak = word.lower().strip("'") in WEAK_WORDS and n < len(words) - 1
            marks = ["x" if weak else "/"]
        else:
            marks = [{"1": "/", "2": "\\", "0": "x"}[v[-1]] for v in vowels]
        stress.extend(marks)
        # carry the sung stress into the phone so the rhyme starts at a syllable that is really stressed
        it = iter(marks)
        phones.extend(p[:-1] + ("0" if next(it) == "x" else "1") if _is_vowel(p) else p for p in ph)

    vowel_idx = [i for i, p in enumerate(phones) if _is_vowel(p)]
    stressed = [i for i in vowel_idx if phones[i].endswith("1")]
    start = stressed[-1] if stressed else (vowel_idx[-1] if vowel_idx else 0)
    strip = lambda p: p[:-1] if _is_vowel(p) else p  # noqa: E731
    return {
        "text": text,
        "syllables": len(vowel_idx),
        "stress": "".join(stress),
        "guessed": guessed,
        "last_word": words[-1].lower().strip("'.") if words else "",
        "rhyme": tuple(strip(p) for p in phones[start:]),
        "rhyme_vowels": tuple(strip(phones[i]) for i in vowel_idx if i >= start),
        "vowels": tuple(strip(phones[i]) for i in vowel_idx),
    }


def rhyme_kind(a: dict, b: dict) -> str | None:
    """How two analysed lines rhyme at the end: identity, perfect, slant (same vowels) or None."""
    if not a["rhyme"] or not b["rhyme"]:
        return None
    if a["last_word"] == b["last_word"]:
        return "identity"
    if a["rhyme"] == b["rhyme"]:
        return "perfect"
    if a["rhyme_vowels"] == b["rhyme_vowels"]:
        return "slant"
    return None


def shared_tail(a: dict, b: dict) -> int:
    """How many syllables, counted back from the line end, carry the same vowel."""
    n = 0
    for va, vb in zip(reversed(a["vowels"]), reversed(b["vowels"])):
        if va != vb:
            break
        n += 1
    return n


def analyze_section(lines: list[str]) -> list[dict]:
    rows = [analyze_line(t) for t in lines]
    letters: list[str] = []
    kinds = [[rhyme_kind(rows[j], rows[i]) for j in range(i)] for i in range(len(rows))]
    # lines that rhyme exactly with some other line; a slant rhyme only pairs lines that have nothing closer
    exact_lines = {x for i, ks in enumerate(kinds) for j, k in enumerate(ks) if k and k != "slant" for x in (i, j)}
    for i, row in enumerate(rows):
        row.update(partner=None, kind=None, multi=0, flags=[])
        found = [(j, k) for j, k in enumerate(kinds[i]) if k]
        exact = [f for f in found if f[1] != "slant"]
        best = exact[0] if exact else (found[0] if found and i not in exact_lines else None)
        if best:
            row.update(partner=best[0], kind=best[1], multi=shared_tail(rows[best[0]], row))
            letters.append(letters[best[0]])
        else:
            letters.append(chr(ord("A") + len(set(letters))) if len(set(letters)) < 26 else "?")
    partnered = {r["partner"] for r in rows if r["partner"] is not None}
    median = statistics.median(r["syllables"] for r in rows) if rows else 0
    for i, row in enumerate(rows):
        row["letter"] = letters[i]
        if row["partner"] is None and i not in partnered:
            row["flags"].append("no rhyme partner in this section")
        if row["kind"] == "identity":
            row["flags"].append(f"rhymes '{row['last_word']}' with itself")
        if abs(row["syllables"] - median) > LENGTH_SPREAD:
            row["flags"].append(f"{row['syllables']} syllables against a section median of {median:g}")
        if row["guessed"]:
            row["flags"].append("guessed: " + ", ".join(row["guessed"]))
    return rows


def resolve_sections(lyrics: dict) -> list[dict]:
    """Sections with their lines as text; a `repeat` section takes the lines of the one it names."""
    by_id = {s.get("id"): s for s in lyrics.get("sections", [])}
    out = []
    for s in lyrics.get("sections", []):
        src = by_id.get(s.get("repeat"), s) if s.get("repeat") else s
        out.append({**s, "texts": [ln.get("text", "") for ln in src.get("lines", [])]})
    return out


def analyze_lyrics(lyrics: dict) -> list[dict]:
    return [{"id": s.get("id"), "kind": s.get("kind"), "repeat": s.get("repeat"),
             "rows": analyze_section(s["texts"])} for s in resolve_sections(lyrics)]


def format_table(report: list[dict]) -> str:
    """Markdown tables, one per section. Repeated sections are listed once."""
    out = []
    for sec in report:
        if sec["repeat"]:
            continue
        scheme = "".join(r["letter"] for r in sec["rows"])
        out.append(f"### {sec['id']} ({sec['kind']}) — scheme {scheme}\n")
        out.append("| # | Line | Syl | Stress | Rhyme | Notes |")
        out.append("|---|---|---|---|---|---|")
        for i, r in enumerate(sec["rows"], 1):
            rhyme = r["letter"]
            if r["partner"] is not None:
                rhyme += f" · {r['kind']} with {r['partner'] + 1}"
                if r["multi"] > 1:
                    rhyme += f", {r['multi']} syllables"
            out.append(f"| {i} | {r['text']} | {r['syllables']} | `{r['stress']}` | {rhyme} | {'; '.join(r['flags'])} |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Syllables, stress and end rhymes of a lyrics.json")
    ap.add_argument("--lyrics", required=True, help="Path of a lyrics.json")
    args = ap.parse_args()
    print(format_table(analyze_lyrics(json.loads(Path(args.lyrics).read_text(encoding="utf-8")))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
