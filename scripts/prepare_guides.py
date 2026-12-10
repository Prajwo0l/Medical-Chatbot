"""Extract page text from US government health publications (public domain) into data/guides.jsonl.

    python scripts/prepare_guides.py <empty download dir>

Reference lists, contents pages and study tables are dropped: they match many queries and answer none.
Left out on purpose: superseded documents (Dietary Guidelines 2020-2025, JNC7 blood pressure 2003) and
the obesity evidence review (mostly study tables). PDFs are not committed, only the extracted text.
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

from pypdf import PdfReader

NHLBI = "https://www.nhlbi.nih.gov"
GUIDES = [  # id, title, publication year, url
    ("activity", "Physical Activity Guidelines for Americans, 2nd edition", 2018,
     "https://health.gov/sites/default/files/2019-09/Physical_Activity_Guidelines_2nd_edition.pdf"),
    ("asthma", "Guidelines for the Diagnosis and Management of Asthma (EPR-3)", 2007,
     NHLBI + "/sites/default/files/media/docs/asthgdln_1.pdf"),
    ("sicklecell", "Evidence-Based Management of Sickle Cell Disease", 2014,
     NHLBI + "/sites/default/files/media/docs/sickle-cell-disease-report%20020816_0.pdf"),
    ("dash", "Your Guide to Lowering Your Blood Pressure With DASH", 2006,
     NHLBI + "/files/docs/public/heart/new_dash.pdf"),
    ("sleep", "Your Guide to Healthy Sleep", 2011, NHLBI + "/files/docs/public/sleep/healthy_sleep.pdf"),
]
CITATION = re.compile(r"\b(19|20)\d{2}[;:]\s?\d+|\bet al\b|PMID|doi:", re.IGNORECASE)


def is_noise(text: str) -> bool:
    if len(text) < 400:
        return True
    if text.count(". . .") > 5 or text.count("....") > 5:  # contents page
        return True
    if len(CITATION.findall(text)) >= 6:  # reference list
        return True
    return sum(c.isdigit() for c in text) / len(text) > 0.12  # study table


def clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text.replace("\x00", ""))
    return re.sub(r"[ \t]+", " ", re.sub(r"\s*\n\s*", "\n", text)).strip()


def main(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for gid, title, year, url in GUIDES:
        pdf = folder / f"{gid}.pdf"
        if not pdf.exists():
            urllib.request.urlretrieve(url, pdf)
        pages = [clean(p.extract_text() or "") for p in PdfReader(pdf).pages]
        kept = [(i, t) for i, t in enumerate(pages) if not is_noise(t)]
        print(f"{gid}: kept {len(kept)} of {len(pages)} pages")
        rows += [{"id": gid, "title": title, "year": year, "url": url, "page": i, "text": t} for i, t in kept]
    out = Path(__file__).resolve().parent.parent / "data" / "guides.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} pages, {sum(len(r['text']) for r in rows)} chars -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
