"""Convert MedlinePlus Genetics health-condition summaries into data/genetics.jsonl.

MedlinePlus lists the summaries on its Genetics pages as public domain
(https://medlineplus.gov/about/using/usingcontent/). Source: MedlinePlus, National Library of
Medicine. Download https://medlineplus.gov/download/ghr-summaries.xml, then:

    python scripts/prepare_genetics.py path/to/ghr-summaries.xml
"""
import json
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "genetics.jsonl"


def main(path: str):
    root = ET.parse(path).getroot()
    ns = root.tag.split("}")[0] + "}"
    rows = []
    for c in root.findall(ns + "health-condition-summary"):
        name = c.findtext(ns + "name", "").strip()
        parts = []
        for t in c.iter(ns + "text"):
            role = t.findtext(ns + "text-role", "").strip()
            html = t.find(ns + "html")
            if html is None:
                continue
            body = "\n".join(" ".join("".join(el.itertext()).split()) for el in html)
            parts.append(f"{role.capitalize()}: {body}" if role != "description" else body)
        text = "\n".join(parts).strip()
        if name and len(text) >= 200:
            url = c.findtext(ns + "ghr-page", "").strip()
            rows.append({"id": url.rsplit("/", 1)[-1], "title": name, "url": url,
                         "retrieved": date.today().isoformat(), "text": text})
    rows.sort(key=lambda r: r["title"])
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} conditions, {sum(len(r['text']) for r in rows):,} characters -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
