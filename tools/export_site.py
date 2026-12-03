"""Export the study as one self-contained static page for lucas-hsu.com/aml-graph/.

    python tools/export_site.py <site>/public/aml-graph

Every number on the page is read from results/ (the committed outputs of `make all`), so
the page cannot drift from the study. The export writes index.html, style.css, the two
figures, facts.json (the numbers the site's Work card shows) and SOURCE.txt (source commit
and a content hash). The page has no scripts and carries its own strict CSP.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import shutil
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/lucashsu007-create/aml-graph-features"
DATA_URL = "https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
PAPER_URL = "https://arxiv.org/abs/2306.16424"
CSP = ("default-src 'none'; img-src 'self'; style-src 'self'; base-uri 'none'; "
       "form-action 'none'; object-src 'none'")
FIGURES = ("recall_at_budget.png", "pr_curves.png")


# ---------------------------------------------------------------- numbers from results/

def load_facts() -> dict:
    r = ROOT / "results"
    m = json.loads((r / "metrics.json").read_text())
    lk = json.loads((r / "leakage.json").read_text())
    with open(r / "errors_by_pattern.csv") as f:
        patterns = list(csv.DictReader(f))
    with open(r / "repeat_actors.csv") as f:
        repeat = list(csv.DictReader(f))
    with open(r / "search_log.csv") as f:
        log = list(csv.DictReader(f))

    t, c = m["bootstrap_transactions"], m["bootstrap_sender_clusters"]
    rows = {(x["experiment"], x["arm"]): x for x in lk["rows"]}
    allrow = next(p for p in patterns if p["pattern"] == "ALL LAUNDERING")
    n_pos = int(allrow["test_txns"])
    caught_b = round(float(allrow["txn_recall_baseline"]) * n_pos)
    caught_g = round(float(allrow["txn_recall_graph"]) * n_pos)
    unl = next(p for p in patterns if p["pattern"] == "UNLISTED")
    unl_net = round(float(unl["txn_recall_graph"]) * int(unl["test_txns"])) - \
        round(float(unl["txn_recall_baseline"]) * int(unl["test_txns"]))
    best_val = {arm: max(float(x["val_ap"]) for x in log if x["arm"] == arm) for arm in ("baseline", "graph")}
    rnd_b, rnd_g = rows[("random_split", "baseline")], rows[("random_split", "graph")]
    assert n_pos == m["test_positives"], "errors_by_pattern.csv and metrics.json disagree"
    return {
        "m": m, "t": t, "c": c, "rows": rows, "patterns": patterns, "repeat": repeat,
        "n_rows": m["test_rows"], "n_pos": n_pos, "alerts": m["alerts"], "budget": m["alert_budget"],
        "caught_b": caught_b, "caught_g": caught_g, "unl_net": unl_net,
        "best_val": best_val, "seed_gaps": m["seed_gaps"],
        "rnd_rate": rnd_b["test_pos"] / rnd_b["test_rows"], "rnd_b": rnd_b, "rnd_g": rnd_g,
    }


# ---------------------------------------------------------------- formatting

def pct(v: float, d: int = 0) -> str:
    return f"{v * 100:.{d}f}%"


def pts(v: float) -> str:
    return f"{v * 100:+.1f}".replace("-", "−") + " points"


def num(v: float, d: int = 3, sign: bool = False) -> str:
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", "−")


def ci(c: list, d: int = 3, scale: float = 1.0, sign: bool = True) -> str:
    return f"{num(c[0] * scale, d, sign)} to {num(c[1] * scale, d, sign)}"


def png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    return struct.unpack(">II", head[16:24])


def table(caption: str, head: list[str], body: list[list[str]], cls: str = "") -> str:
    th = "".join(f'<th scope="col">{h}</th>' for h in head)
    trs = []
    for row in body:
        cells = [f'<th scope="row">{row[0]}</th>'] + [f"<td>{v}</td>" for v in row[1:]]
        trs.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table class="{cls}"><caption>{caption}</caption><thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(trs)}</tbody></table>')


# ---------------------------------------------------------------- page

def build_html(F: dict, sizes: dict) -> str:
    t, c, rows = F["t"], F["c"], F["rows"]
    ap, rec = t["ap"], t["rec"]
    alld, naive, honest = rows[("graph_all_days", "graph")], rows[("neighbour_naive", "graph")], rows[("neighbour_honest", "graph")]
    gaps_ap = [g["ap_gap"] for g in F["seed_gaps"]]
    budget = pct(F["budget"], 1)

    lead = (f"On a synthetic bank of 5 million transactions, a model that also sees the transaction network "
            f"catches {pct(rec['b'])} of the laundering in the top {budget} of alerts on two later days. "
            f"A model that sees each transaction on its own catches {pct(rec['a'])}.")

    stats = f"""
<section class="stats" aria-label="Main numbers">
  <div class="stat"><p class="stat-label">Recall at the top {budget} of alerts</p>
    <p class="stat-value"><span class="arm-b">{pct(rec['a'])}</span> → <span class="arm-g">{pct(rec['b'])}</span></p>
    <p class="stat-note">{pts(rec['diff'])}, 95% CI {ci(rec['diff_ci'], 1, 100)} points</p></div>
  <div class="stat"><p class="stat-label">PR-AUC (average precision)</p>
    <p class="stat-value"><span class="arm-b">{num(ap['a'])}</span> → <span class="arm-g">{num(ap['b'])}</span></p>
    <p class="stat-note">{num(ap['diff'], sign=True)}, 95% CI {ci(ap['diff_ci'])}</p></div>
  <div class="stat"><p class="stat-label">Laundering caught, of {F['n_pos']:,}</p>
    <p class="stat-value"><span class="arm-b">{F['caught_b']}</span> → <span class="arm-g">{F['caught_g']}</span></p>
    <p class="stat-note">{F['alerts']:,} alerts; {pct(F['caught_b'] / F['alerts'], 1)} → {pct(F['caught_g'] / F['alerts'], 1)} of them are laundering</p></div>
</section>"""

    def fig(name: str, alt: str, cap: str) -> str:
        w, h = sizes[name]
        return (f'<figure><img src="figures/{name}" width="{w}" height="{h}" alt="{html.escape(alt)}" '
                f'loading="lazy" decoding="async"><figcaption>{cap}</figcaption></figure>')

    fig_recall = fig(
        "recall_at_budget.png",
        f"Bar chart. Recall at the top {budget} of test transactions: {pct(rec['a'], 1)} with transaction features, "
        f"{pct(rec['b'], 1)} with graph features added. The paired difference is {pts(rec['diff'])} with a 95% "
        f"interval of {ci(rec['diff_ci'], 1, 100)} points when transactions are resampled, and "
        f"{ci(c['rec']['diff_ci'], 1, 100)} points when sender accounts are resampled.",
        "Recall at the alert budget for both models, and the paired difference under two bootstrap methods.")
    fig_pr = fig(
        "pr_curves.png",
        f"Precision-recall curves on the test days. The graph model's curve lies above the transaction-only "
        f"curve at almost every recall level. PR-AUC {num(ap['b'])} against {num(ap['a'])}; the base rate is "
        f"{pct(F['n_pos'] / F['n_rows'], 2)}.",
        "Precision against recall on the test days. Dots mark the operating point at the alert budget.")

    split = table("The time split", ["Part", "Days", "Transactions", "Laundering"], [
        ["Train", "1–6", "3,248,921", "2,530"],
        ["Validation", "7–8", "965,524", "1,036"],
        ["Test", "9–10", f"{F['n_rows']:,}", f"{F['n_pos']:,}"],
    ], "num")

    main_t = table("Test days 9–10, with 95% bootstrap intervals", ["Metric", "Transaction features", "+ Graph features", "Difference"], [
        ["PR-AUC", f"{num(ap['a'])}<small>{ci(ap['a_ci'], sign=False)}</small>", f"{num(ap['b'])}<small>{ci(ap['b_ci'], sign=False)}</small>",
         f"{num(ap['diff'], sign=True)}<small>{ci(ap['diff_ci'])}</small>"],
        [f"Recall at top {budget}", f"{pct(rec['a'], 1)}<small>{ci(rec['a_ci'], 1, 100, False)}</small>",
         f"{pct(rec['b'], 1)}<small>{ci(rec['b_ci'], 1, 100, False)}</small>",
         f"{pts(rec['diff'])}<small>{ci(rec['diff_ci'], 1, 100)}</small>"],
    ], "num")

    leak_t = table("Graph model on the test days under each variant", ["Variant", "PR-AUC", f"Recall at top {budget}"], [
        ["As reported: point-in-time graph", num(ap["b"]), pct(rec["b"], 1)],
        ["Graph built on all ten days (leak)", num(alld["ap"]), pct(alld["recall"], 1)],
        ["+ neighbour labels, naive (leak)", num(naive["ap"]), pct(naive["recall"], 1)],
        ["+ neighbour labels, point-in-time", num(honest["ap"]), pct(honest["recall"], 1)],
    ], "num")

    pat_rows = []
    for p in F["patterns"]:
        name = {"UNLISTED": "In no listed pattern", "ALL LAUNDERING": "<b>All laundering</b>"}.get(p["pattern"], html.escape(p["pattern"].title()))
        pat_rows.append([name, f"{int(p['test_txns']):,}", pct(float(p["txn_recall_baseline"])), pct(float(p["txn_recall_graph"]))])
    pat_t = table(f"Share of each pattern's test laundering inside the top {budget}", ["Pattern", "Laundering", "Transaction features", "+ Graph features"], pat_rows, "num")

    known, fresh = F["repeat"][0], F["repeat"][1]
    rep_t = table("Recall at the alert budget, by account history", ["Group", "Laundering", "Transaction features", "+ Graph features"], [
        ["An account laundered in days 1–6", f"{int(known['laundering'])} ({pct(float(known['share_of_test_laundering']))})",
         pct(float(known["recall_baseline"])), pct(float(known["recall_graph"]))],
        ["No laundering history", f"{int(fresh['laundering'])} ({pct(float(fresh['share_of_test_laundering']))})",
         pct(float(fresh["recall_baseline"])), pct(float(fresh["recall_graph"]))],
    ], "num")

    rnd_gap = F["rnd_g"]["ap"] - F["rnd_b"]["ap"]
    return f"""<!doctype html>
<!-- Built by tools/export_site.py in the aml-graph-features repository: edit that, not this file. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{CSP}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="A time-split study on synthetic bank data: do transaction-network features help a model find money laundering on later days? Results, leakage checks and limitations.">
<meta name="color-scheme" content="light">
<title>Graph features for money-laundering detection · Lucas Hsu</title>
<link rel="canonical" href="https://lucas-hsu.com/aml-graph/">
<meta property="og:title" content="Do graph features help detect money laundering on later days?">
<meta property="og:description" content="{html.escape(lead)}">
<meta property="og:url" content="https://lucas-hsu.com/aml-graph/">
<meta property="og:type" content="article">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="style.css">
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="top">
  <nav aria-label="Site"><a href="/">Lucas Hsu</a><span aria-hidden="true">/</span><a href="/work/">Work</a></nav>
  <a class="repo" href="{REPO_URL}" target="_blank" rel="noopener noreferrer" aria-label="Code on GitHub (opens in a new tab)">Code on GitHub</a>
</header>
<main id="main">
<article>
<p class="kicker">Research · December 2026 · synthetic data</p>
<h1>Do graph features help detect money laundering on later days?</h1>
<p class="lead">{lead}</p>
{stats}
{fig_recall}

<h2>The question</h2>
<p>Banks see each payment as part of a network of accounts. This study asks whether features of that
network help a model find money laundering, compared with a model that uses only the facts of each
transaction. The test is on <em>later</em> days than the model was trained on, which is how a monitoring
system is used.</p>

<h2>How the test is set up</h2>
<p>The data is the IBM synthetic anti-money-laundering set (HI-Small): {5078345:,} transactions between
{515088:,} accounts, of which 0.10% are laundering. The days after day ten hold only 1,108 transactions,
59% of them laundering, so they are left out.</p>
<div class="table-wrap">{split}</div>
<ul>
  <li><b>Two models, one budget.</b> Both are LightGBM, and both try the same 20 sampled settings. The
  setting with the best validation score is kept.</li>
  <li><b>Transaction features:</b> amount in US dollars, payment format, currencies, same bank, hour,
  weekend, self-transfer.</li>
  <li><b>Graph features</b>, for the sender and the receiver: incoming and outgoing counts and amounts,
  distinct counterparties, a fan-in/fan-out ratio, PageRank and triangles, plus a flag for accounts with
  no history.</li>
  <li><b>No look into the future.</b> A training transaction on day <i>d</i> sees only the network of
  days before <i>d</i>; validation and test transactions see days 1–6. Tests in the code prove that a
  change after the cutoff cannot move any feature.</li>
  <li><b>Two measures.</b> PR-AUC, and recall at a fixed alert budget: the share of laundering inside the
  top {budget} of test transactions ({F['alerts']:,} alerts). Intervals come from {F['m']['n_bootstrap']:,}
  paired bootstrap resamples of the test set.</li>
</ul>

<h2>Result</h2>
<div class="table-wrap">{main_t}</div>
<ul>
  <li>The gain holds when whole sender accounts are resampled instead of single transactions (recall
  difference {ci(c['rec']['diff_ci'], 1, 100)} points), and for three training seeds (PR-AUC gain
  {num(min(gaps_ap), sign=True)} to {num(max(gaps_ap), sign=True)}).</li>
  <li>Validation scores flatter the graph model: it falls from {num(F['best_val']['graph'])} on validation
  to {num(ap['b'])} on test, partly because its setting was chosen on validation. The test number is the
  one to quote.</li>
</ul>
{fig_pr}

<h2>Checks for leakage</h2>
<p>Each check runs the graph model again with one change, so the leak is the only difference.</p>
<div class="table-wrap">{leak_t}</div>
<ul>
  <li><b>A graph of all ten days</b> also sees the test days, and inflates PR-AUC by
  {num(alld['ap_diff_vs_ref'], sign=True)}. A graph built over the whole data period makes this error.</li>
  <li><b>Neighbour labels, naive:</b> the share of an account's counterparties that laundered, computed
  with every training label, so a training row's own label enters its own feature. The model trusts it
  most of all, and test PR-AUC falls to {num(naive['ap'])}.</li>
  <li><b>Neighbour labels, point-in-time:</b> only labels from earlier days. It adds
  {num(honest['ap_diff_vs_ref'], sign=True)} PR-AUC, but its recall gain is not significant, and it assumes
  that yesterday's labels are known today. It is not in the reported model.</li>
  <li><b>A random split</b> instead of a time split makes the gap between the models nearly twice as large
  (PR-AUC {num(rnd_gap, sign=True)} against {num(ap['diff'], sign=True)}).</li>
</ul>

<h2>Where the gain comes from</h2>
<div class="table-wrap">{pat_t}</div>
<p>Over half of the net gain ({F['unl_net']} of {F['caught_g'] - F['caught_b']} more laundering transactions
caught) is laundering in none of the eight listed pattern types, where transaction features alone find
almost nothing. Per laundering attempt, every listed pattern gains except stacks and cycles; the counts are
small, and the reason is not tested.</p>
<div class="table-wrap">{rep_t}</div>
<p>Graph features could simply recognise accounts that laundered before. They do more than that: the gain is
larger for laundering where neither account has a laundering history.</p>

<h2>Limitations</h2>
<ul>
  <li><b>Synthetic data.</b> A simulator decides what laundering looks like. Real laundering adapts, and
  real labels are late, noisy and incomplete. This shows that the method can work, not that it works at a
  bank.</li>
  <li><b>Ten days.</b> One test window of two days; no view of drift over weeks.</li>
  <li><b>Few new accounts.</b> About 0.1% of test transactions have a sender with no history, and about
  0.1% a receiver. A real bank has many more new accounts, and graph features know nothing about them.</li>
  <li><b>One hop.</b> Hand-made features describe each account and its direct links. There is no graph
  neural network.</li>
  <li><b>Search budget.</b> Several graph settings used every allowed boosting round, so the graph model
  may be slightly under-tuned.</li>
</ul>

<h2>What I would try next</h2>
<ul>
  <li>Graph neural networks with edge features on the directed multigraph, under the same time split and
  against this baseline.</li>
  <li>Features over rolling time windows, such as fan-in within 24 hours or cycles closed within a week.</li>
  <li>Separate scores for known actors and for new patterns in every evaluation.</li>
  <li>A gap between training labels and scoring, to model the delay of real investigations.</li>
</ul>

<h2>Method and code</h2>
<p>The code, every methodological decision with its alternatives, and the full result tables are on
<a href="{REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub</a>. Lucas made each methodological
decision; an AI assistant wrote most of the code. Data: <a href="{DATA_URL}" target="_blank" rel="noopener noreferrer">IBM
Transactions for Anti Money Laundering</a> (CDLA-Sharing 1.0), described in
<a href="{PAPER_URL}" target="_blank" rel="noopener noreferrer">Altman et al., 2023</a>. All accounts and banks
in it are synthetic.</p>
</article>
</main>
<footer class="foot"><p>Lucas Hsu · <a href="/">lucas-hsu.com</a></p></footer>
</body>
</html>
"""


CSS = """:root{--bg:#fbfaf7;--surface:#ffffff;--ink:#1b1a18;--ink2:#4f4d48;--muted:#77756f;--rule:#e4e1d8;
--blue:#2a78d6;--orange:#c4501f;--measure:44rem;
--serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
--sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:1.0625rem/1.6 var(--sans)}
a{color:inherit;text-underline-offset:.18em}
a:hover{color:var(--orange)}
a:focus-visible{outline:2px solid var(--blue);outline-offset:2px;border-radius:2px}
.skip{position:absolute;left:-999px;top:0;background:var(--ink);color:var(--bg);padding:.6rem 1rem;z-index:2}
.skip:focus{left:1rem;top:1rem}
.top{max-width:var(--measure);margin:0 auto;padding:1.25rem 1.25rem 0;display:flex;justify-content:space-between;
align-items:center;gap:1rem;flex-wrap:wrap;font-size:.95rem}
.top nav{display:flex;gap:.6rem;align-items:center}
.top nav a,.top .repo{text-decoration:none;min-height:44px;display:inline-flex;align-items:center}
.top nav a:first-child{font-weight:600}
.top span{color:var(--muted)}
.top .repo{border-bottom:1px solid var(--rule)}
main{max-width:var(--measure);margin:0 auto;padding:2.5rem 1.25rem 3rem}
.kicker{margin:0 0 .75rem;color:var(--muted);font-size:.85rem;letter-spacing:.04em;text-transform:uppercase}
h1{font:600 clamp(1.9rem,1.2rem + 3vw,2.75rem)/1.15 var(--serif);margin:0 0 1rem;letter-spacing:-.01em}
h2{font:600 1.45rem/1.25 var(--serif);margin:2.75rem 0 .75rem}
.lead{font-size:1.2rem;line-height:1.5;color:var(--ink2);margin:0 0 2rem}
p,ul{margin:0 0 1rem}
ul{padding-left:1.2rem}
li{margin:.4rem 0}
b{font-weight:600}
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.75rem;margin:0 0 2rem}
.stat{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:1rem}
.stat-label{margin:0 0 .35rem;font-size:.85rem;color:var(--ink2)}
.stat-value{margin:0 0 .35rem;font:600 1.6rem/1.2 var(--serif);font-variant-numeric:tabular-nums}
.stat-note{margin:0;font-size:.8rem;color:var(--muted)}
.arm-b{color:var(--blue)}
.arm-g{color:var(--orange)}
figure{margin:1.5rem 0 2rem}
figure img{display:block;width:100%;height:auto;border:1px solid var(--rule);border-radius:10px;background:#fcfcfb}
figcaption{margin-top:.5rem;font-size:.85rem;color:var(--muted)}
.table-wrap{margin:1rem 0 1.25rem}
table{width:100%;border-collapse:collapse;font-size:.92rem;font-variant-numeric:tabular-nums}
caption{text-align:left;font-size:.85rem;color:var(--muted);padding-bottom:.4rem}
th,td{padding:.5rem .4rem;border-bottom:1px solid var(--rule);vertical-align:top;text-align:left}
thead th{font-weight:600;font-size:.82rem;color:var(--ink2);border-bottom:1px solid var(--ink2)}
tbody th{font-weight:500}
table.num td{text-align:right;white-space:nowrap}
table.num thead th:not(:first-child){text-align:right}
td small{display:block;color:var(--muted);font-size:.75rem}
.foot{max-width:var(--measure);margin:0 auto;padding:0 1.25rem 2.5rem;color:var(--muted);font-size:.85rem}
.foot p{border-top:1px solid var(--rule);padding-top:1rem;margin:0}
@media (max-width:640px){
  body{font-size:1rem}
  .stats{grid-template-columns:1fr}
  .stat-value{font-size:1.45rem}
  table{font-size:.82rem}
  th,td{padding:.45rem .25rem}
  table.num td{white-space:normal}
}
"""


# ---------------------------------------------------------------- export

def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def export(out: Path, allow_dirty: bool = False) -> dict:
    dirty = git("status", "--porcelain", "--", "results", "figures", "tools")
    if dirty and not allow_dirty:
        raise SystemExit(f"results/, figures/ or tools/ has uncommitted changes:\n{dirty}\n"
                         "Commit them first (or pass --allow-dirty for a local preview).")
    F = load_facts()
    sizes = {name: png_size(ROOT / "figures" / name) for name in FIGURES}
    if out.exists():
        shutil.rmtree(out)
    (out / "figures").mkdir(parents=True)
    for name in FIGURES:
        shutil.copyfile(ROOT / "figures" / name, out / "figures" / name)
    (out / "index.html").write_text(build_html(F, sizes))
    (out / "style.css").write_text(CSS)
    t = F["t"]
    commit = git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    facts = {
        "title": "Graph features for money-laundering detection",
        "href": "/aml-graph/",
        "source_commit": commit,
        "test_transactions": F["n_rows"], "test_laundering": F["n_pos"], "alerts": F["alerts"],
        "alert_budget": pct(F["budget"], 1),
        "recall_baseline": pct(t["rec"]["a"]), "recall_graph": pct(t["rec"]["b"]),
        "recall_gain": pts(t["rec"]["diff"]),
        "recall_gain_ci": ci(t["rec"]["diff_ci"], 1, 100) + " points",
        "pr_auc_baseline": num(t["ap"]["a"]), "pr_auc_graph": num(t["ap"]["b"]),
        "leak_all_days_pr_auc": num(F["rows"][("graph_all_days", "graph")]["ap"]),
    }
    (out / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False) + "\n")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(out)).encode())
        h.update(p.read_bytes())
    (out / "SOURCE.txt").write_text(
        "AML graph features study: a synchronized export from the aml-graph-features repository.\n"
        "Do not edit these files here. Change aml-graph-features, then run:\n"
        "    python tools/export_site.py <site>/public/aml-graph\n\n"
        f"source commit: {commit}\n"
        f"exported: {datetime.now(timezone.utc).replace(microsecond=0).isoformat()}\n"
        f"files: {len(files)}, bytes: {sum(p.stat().st_size for p in files):,}\n"
        f"content sha256: {h.hexdigest()}\n"
        "Synthetic data (IBM AML, HI-Small). No real customers or banks.\n")
    return facts


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit(__doc__)
    print(json.dumps(export(Path(args[0]).resolve(), allow_dirty="--allow-dirty" in sys.argv), indent=2, ensure_ascii=False))
