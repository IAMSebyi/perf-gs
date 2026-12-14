# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Keep documentation links, llms.txt parity, and project-page JSON-LD valid."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_markdown_and_html_local_links_resolve() -> None:
    missing: list[tuple[str, str]] = []
    md_files = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel = target.split("#")[0]
            if rel and not (md.parent / rel).resolve().exists():
                missing.append((md.relative_to(ROOT).as_posix(), target))
        for target in re.findall(r'(?:href|src)="([^"]+)"', text):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel = target.split("#")[0]
            if rel and not (md.parent / rel).resolve().exists():
                missing.append((md.relative_to(ROOT).as_posix(), target))

    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for _, target in re.findall(r'(href|src)="([^"]+)"', html):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        rel = target.split("#")[0]
        if rel and not (ROOT / "docs" / rel).exists():
            missing.append(("docs/index.html", target))

    assert missing == [], f"Broken local doc links: {missing}"


def test_llms_txt_parity_and_targets() -> None:
    root_text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    docs_text = (ROOT / "docs" / "llms.txt").read_text(encoding="utf-8")
    assert root_text == docs_text, "llms.txt and docs/llms.txt must stay identical"

    missing: list[str] = []
    for url in re.findall(r"https://[^\s\)]+", root_text):
        if url.startswith("https://github.com/electronicarts/perf-gs/blob/HEAD/"):
            rel = url.split("/blob/HEAD/", 1)[1].split("#")[0]
            if not (ROOT / rel).exists():
                missing.append(rel)
        elif (
            url.startswith("https://electronicarts.github.io/perf-gs/")
            and url != "https://electronicarts.github.io/perf-gs/"
        ):
            rel = url.split("/perf-gs/", 1)[1].split("#")[0]
            if not (ROOT / "docs" / rel).exists():
                missing.append(f"docs/{rel}")
    assert missing == [], f"Missing files referenced in llms.txt: {missing}"


def test_project_page_json_ld_matches_visible_faq() -> None:
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    blocks = re.findall(r'<script type="application/ld\+json">\s*(.*?)\s*</script>', html, re.S)
    assert len(blocks) == 1
    data = json.loads(blocks[0])
    faq_nodes = [n for n in data["@graph"] if n.get("@type") == "FAQPage"]
    assert len(faq_nodes) == 1
    ld_questions = [item["name"] for item in faq_nodes[0]["mainEntity"]]

    faq_section = re.search(r'<section[^>]+id="faq"[^>]*>(.*?)</section>', html, re.S)
    assert faq_section is not None
    visible_questions = re.findall(r"<h3>(.*?)</h3>", faq_section.group(1), re.S)
    assert ld_questions == visible_questions
