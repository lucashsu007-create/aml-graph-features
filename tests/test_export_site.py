"""The web export: self-contained, script-free, and every headline number equals results/."""

import json
import re

from tools.export_site import export


def test_export_is_self_contained_and_matches_results(tmp_path):
    out = tmp_path / "aml-graph"
    facts = export(out, allow_dirty=True)
    page = (out / "index.html").read_text()
    for name in ("index.html", "style.css", "facts.json", "SOURCE.txt",
                 "figures/recall_at_budget.png", "figures/pr_curves.png"):
        assert (out / name).is_file(), name
    assert "<script" not in page                                                   # no scripts
    assert not re.search(r"\son[a-z]+=", page)                                       # no inline handlers
    assert 'http-equiv="Content-Security-Policy"' in page and "style=" not in page
    for href in re.findall(r'href="([^"]+)"', page):
        assert href.startswith(("/", "#", "https://", "style.css")), href
    for tag in re.findall(r'<a [^>]*target="_blank"[^>]*>', page):
        assert 'rel="noopener noreferrer"' in tag
    for img in re.findall(r"<img [^>]*>", page):
        assert "width=" in img and "height=" in img and 'alt="' in img

    m = json.load(open("results/metrics.json"))
    t = m["bootstrap_transactions"]
    assert facts["recall_graph"] == f"{t['rec']['b'] * 100:.0f}%"
    assert facts["pr_auc_graph"] == f"{t['ap']['b']:.3f}"
    assert facts["test_laundering"] == m["test_positives"]
    assert facts["pr_auc_graph"] in page and facts["recall_gain"] in page
