"""Convert the official MedlinePlus health-topic XML into data/medlineplus.jsonl.

Only the English health-topic summaries are kept: MedlinePlus states these are public domain
(https://medlineplus.gov/about/using/usingcontent/). Credit: MedlinePlus, National Library of
Medicine. Download the XML from https://medlineplus.gov/xml.html, then:

    python scripts/prepare_medlineplus.py path/to/mplus_topics_YYYY-MM-DD.xml
"""
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "medlineplus.jsonl"


def to_text(summary: str) -> str:
    s = re.sub(r"<li[^>]*>", "\n- ", summary)
    s = re.sub(r"</(p|h\d|ul|ol)>|<br\s*/?>", "\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s).strip()


def main(path: str):
    root = ET.parse(path).getroot()
    version = root.get("date-generated", "")[:10]
    rows = []
    for t in root.findall("health-topic"):
        if t.get("language") != "English":
            continue
        text = to_text(t.findtext("full-summary") or "")
        if len(text) < 200:
            continue
        rows.append({"id": t.get("id"), "title": t.get("title"), "url": t.get("url"),
                     "retrieved": version, "text": text})
    rows.sort(key=lambda r: r["title"])
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} topics, {sum(len(r['text']) for r in rows):,} characters -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
