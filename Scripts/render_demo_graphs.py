"""Render the Neo4j demo graphs to presentation PNGs.

Reads the graphs written by Scripts/build_demo_graphs.py and produces, per
dataset, a full ~1000-node overview and a ~100-node slide-sized detail view,
each in a light and a dark variant, plus one cross-dataset structure chart.

Encoding (three categorical slots, validated all-pairs in both modes):

    Question          orange, square
    Gold document     blue,   circle      -- cited by a question's supporting_facts
    Linked document   aqua,   small circle -- reached only through wiki links

Colour is never the only channel: node role also differs by shape and size,
and the two relationship types differ by line style (SUPPORTED_BY solid,
LINKS_TO dashed). That secondary encoding is required here - aqua/orange fall
in the CVD floor band under tritanopia, and aqua sits below 3:1 contrast on
the light surface.

Usage:
    python Scripts/render_demo_graphs.py
"""

from __future__ import annotations

import heapq
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GRAPHDIR = os.path.join(REPO, "Data", "DemoGraphs")
OUTDIR = os.path.join(REPO, "images", "neo4j_demo")

DATASETS = ["2Wiki", "Hotpot", "MuSiQue"]
FULLNAME = {"2Wiki": "2WikiMultiHopQA", "Hotpot": "HotpotQA", "MuSiQue": "MuSiQue"}

THEME = {
    "light": {
        "surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e",
        "grid": "#d9d8d3",
        "question": "#eb6834", "gold": "#2a78d6", "linked": "#1baf7a",
        "edge_sup": "#8a8880", "edge_link": "#b4b2aa",
    },
    "dark": {
        "surface": "#1a1a19", "text": "#ffffff", "muted": "#c3c2b7",
        "grid": "#3a3a37",
        "question": "#d95926", "gold": "#3987e5", "linked": "#199e70",
        "edge_sup": "#7d7b74", "edge_link": "#55534d",
    },
}


def load_graph(ds):
    with open(os.path.join(GRAPHDIR, f"{ds}_graph.json"), encoding="utf-8") as f:
        g = json.load(f)
    G = nx.Graph()
    for q in g["questions"]:
        G.add_node(("Q", q["qid"]), role="question", label=q["qtype"],
                   title=q["question"])
    for d in g["documents"]:
        G.add_node(("D", d["key"]),
                   role="gold" if d["is_gold"] else "linked",
                   label=d["title"], title=d["title"])
    for e in g["supported_by"]:
        if ("Q", e["qid"]) in G and ("D", e["doc"]) in G:
            G.add_edge(("Q", e["qid"]), ("D", e["doc"]), kind="sup")
    for s, t in g["links_to"]:
        if ("D", s) in G and ("D", t) in G:
            G.add_edge(("D", s), ("D", t), kind="link")
    return G


def layout_packed(G, seed=7, pad=1.25):
    """Spring-layout each component, then shelf-pack the components.

    networkx scatters disconnected components arbitrarily far apart, which is
    exactly the structure worth showing here - so each component is laid out
    on its own and the components are packed into a tidy grid by size.
    """
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    boxes = []
    for c in comps:
        sub = G.subgraph(c)
        n = sub.number_of_nodes()
        if n == 1:
            pos = {next(iter(c)): (0.0, 0.0)}
            side = 0.6
        else:
            k = 1.4 / math.sqrt(n)
            pos = nx.spring_layout(sub, seed=seed, k=k,
                                   iterations=200 if n < 400 else 90)
            xs = [p[0] for p in pos.values()]
            ys = [p[1] for p in pos.values()]
            w = (max(xs) - min(xs)) or 1e-6
            h = (max(ys) - min(ys)) or 1e-6
            side = math.sqrt(n) * pad
            # One scale for both axes: normalising x and y independently
            # squashes a naturally wide component into the square and makes
            # the giant one unreadable.
            scale = side / max(w, h)
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            pos = {v: ((p[0] - cx) * scale, (p[1] - cy) * scale)
                   for v, p in pos.items()}
        boxes.append((side, pos))

    total = sum(s for s, _ in boxes)
    row_limit = max(total / max(len(boxes) ** 0.5, 1), boxes[0][0]) * 1.1
    out, x, y, row_h = {}, 0.0, 0.0, 0.0
    for side, pos in boxes:
        if x > 0 and x + side > row_limit:
            x, y = 0.0, y - row_h - 0.8
            row_h = 0.0
        for v, p in pos.items():
            out[v] = (x + side / 2 + p[0], y - side / 2 + p[1])
        x += side + 0.8
        row_h = max(row_h, side)
    return out


def pick_demo_subgraph(G, target=100):
    """A connected extract of about `target` nodes.

    Grown outward from the best-connected question of the largest component,
    always through an edge from something already kept, so the result is
    connected by construction. Picking questions and their evidence
    independently instead would induce a subgraph that falls into dozens of
    pieces and reads as "disconnected" on the slide when in the real graph
    they are one component.

    Questions outrank documents at equal depth, which keeps the frame full of
    question-evidence structure rather than one generic hub's spokes.

    Scripts/build_demo_graphs.py enforces that every dataset has a component
    of at least 100 nodes, so this always has room to work; if that is ever
    untrue the assertion below fails rather than a disconnected figure
    shipping quietly.
    """
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    if len(comps[0]) < target:
        raise SystemExit(
            f"largest component is {len(comps[0])} nodes, cannot cut a "
            f"connected {target}-node extract - rebuild with "
            f"Scripts/build_demo_graphs.py --min-core {target}")

    sub = G.subgraph(comps[0])
    rank = {"question": 0, "gold": 1, "linked": 2}
    start = max((v for v, d in sub.nodes(data=True) if d["role"] == "question"),
                key=lambda v: sub.degree(v))
    keep = {start}
    heap = []
    tie = 0
    for n in sub[start]:
        tie += 1
        heapq.heappush(heap, (1, rank[sub.nodes[n]["role"]], tie, n))
    while heap and len(keep) < target:
        depth, _, _, v = heapq.heappop(heap)
        if v in keep:
            continue
        keep.add(v)
        for n in sub[v]:
            if n not in keep:
                tie += 1
                heapq.heappush(
                    heap, (depth + 1, rank[sub.nodes[n]["role"]], tie, n))

    out = G.subgraph(keep).copy()
    assert nx.is_connected(out), "demo extract is not connected"
    return out


def draw(G, ax, th, label_top=0, node_scale=1.0, seed=7):
    pos = layout_packed(G, seed=seed)
    roles = {r: [v for v, d in G.nodes(data=True) if d["role"] == r]
             for r in ("linked", "gold", "question")}

    for kind, colour, style, lw in (
            ("link", th["edge_link"], (0, (3, 2)), 0.7),
            ("sup", th["edge_sup"], "solid", 0.9)):
        es = [e for e in G.edges(data=True) if e[2]["kind"] == kind]
        if es:
            nx.draw_networkx_edges(
                G, pos, edgelist=[(a, b) for a, b, _ in es], ax=ax,
                edge_color=colour, width=lw * node_scale, style=style,
                alpha=0.75)

    spec = {
        "linked": (th["linked"], "o", 42),
        "gold": (th["gold"], "o", 78),
        "question": (th["question"], "s", 72),
    }
    for role in ("linked", "gold", "question"):
        colour, marker, size = spec[role]
        if roles[role]:
            nx.draw_networkx_nodes(
                G, pos, nodelist=roles[role], ax=ax, node_color=colour,
                node_shape=marker, node_size=size * node_scale,
                linewidths=0.9, edgecolors=th["surface"])

    if label_top:
        # Documents only. Question nodes would all be labelled with their
        # type, which repeats a dozen times and says nothing about position.
        deg = sorted(((v, d) for v, d in G.degree
                      if G.nodes[v]["role"] != "question"),
                     key=lambda x: -x[1])[:label_top]
        for v, _ in deg:
            txt = G.nodes[v]["label"]
            txt = (txt[:26] + "…") if len(txt) > 27 else txt
            ax.annotate(txt, pos[v], textcoords="offset points",
                        xytext=(0, 9 * node_scale ** 0.5), ha="center",
                        fontsize=7.2, color=th["text"], zorder=5,
                        bbox=dict(boxstyle="round,pad=0.18", fc=th["surface"],
                                  ec="none", alpha=0.82))
    ax.set_axis_off()
    return pos


def legend_handles(th):
    return [
        Line2D([], [], marker="s", ls="none", ms=8, mfc=th["question"],
               mec=th["surface"], label="Question"),
        Line2D([], [], marker="o", ls="none", ms=8.5, mfc=th["gold"],
               mec=th["surface"], label="Gold document (supporting fact)"),
        Line2D([], [], marker="o", ls="none", ms=6.5, mfc=th["linked"],
               mec=th["surface"], label="Linked document (wiki link only)"),
        Line2D([], [], color=th["edge_sup"], lw=1.4, label="SUPPORTED_BY"),
        Line2D([], [], color=th["edge_link"], lw=1.4, ls=(0, (3, 2)),
               label="LINKS_TO"),
    ]


def fig_graph(G, ds, mode, kind, stats_line, outfile, label_top, node_scale,
              figsize, title, subtitle):
    th = THEME[mode]
    fig, ax = plt.subplots(figsize=figsize, facecolor=th["surface"])
    ax.set_facecolor(th["surface"])
    draw(G, ax, th, label_top=label_top, node_scale=node_scale)
    fig.suptitle(title, x=0.012, y=0.982, ha="left", fontsize=17,
                 fontweight="600", color=th["text"])
    ax.set_title(subtitle, loc="left", fontsize=10.5, color=th["muted"],
                 pad=16, linespacing=1.5)
    leg = ax.legend(handles=legend_handles(th), loc="lower left",
                    bbox_to_anchor=(0.0, -0.045), ncol=5, frameon=False,
                    fontsize=9.2, handletextpad=0.6, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_color(th["muted"])
    fig.text(0.988, 0.012, stats_line, ha="right", va="bottom",
             fontsize=8.6, color=th["muted"])
    fig.tight_layout(rect=(0, 0.035, 1, 0.945))
    fig.savefig(outfile, dpi=200, facecolor=th["surface"])
    plt.close(fig)
    return outfile


def structure_chart(allstats, mode, outfile):
    """Component-size structure per dataset: one bar row per dataset.

    The job is comparing one magnitude (share of nodes) split into three
    named buckets, so it is a stacked bar with direct labels - not a pie and
    not a second axis.
    """
    th = THEME[mode]
    # Drop the isolated bucket entirely when nothing is isolated, rather than
    # shipping a legend entry with no mark anywhere on the chart.
    any_isolated = any(s["isolated_nodes"] for s in allstats.values())
    buckets = ["Largest component", "Other components (2+ nodes)"]
    colours = [th["gold"], th["linked"]]
    if any_isolated:
        buckets.append("Isolated nodes")
        colours.append(th["question"])
    fig, ax = plt.subplots(figsize=(11, 3.5), facecolor=th["surface"])
    ax.set_facecolor(th["surface"])

    ys = range(len(DATASETS))
    for i, ds in enumerate(DATASETS):
        s = allstats[ds]
        largest = s["largest_component"]
        iso = s["isolated_nodes"]
        other = s["nodes"] - largest - iso
        vals = (largest, other, iso) if any_isolated else (largest, other)
        left = 0
        for val, colour in zip(vals, colours):
            ax.barh(i, val, left=left, height=0.52, color=colour,
                    edgecolor=th["surface"], linewidth=2)
            if val > s["nodes"] * 0.045:
                ax.text(left + val / 2, i, f"{val}", ha="center", va="center",
                        fontsize=9.5, color=th["surface"], fontweight="600")
            left += val
        ax.text(left + 12, i, f"{s['components']} components",
                va="center", fontsize=9, color=th["muted"])

    ax.set_yticks(list(ys))
    ax.set_yticklabels([FULLNAME[d] for d in DATASETS], fontsize=10.5,
                       color=th["text"])
    ax.tick_params(axis="x", colors=th["muted"], labelsize=9)
    ax.set_xlim(0, 1180)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    ax.xaxis.grid(True, color=th["grid"], lw=0.7)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    handles = [mpatches.Patch(facecolor=c, edgecolor=th["surface"], label=b)
               for b, c in zip(buckets, colours)]
    leg = ax.legend(handles=handles, loc="upper left",
                    bbox_to_anchor=(0, -0.13), ncol=3, frameon=False,
                    fontsize=9.2, handletextpad=0.6, columnspacing=2.2)
    for t in leg.get_texts():
        t.set_color(th["muted"])
    fig.suptitle("Demo graph structure: how connected each dataset is",
                 x=0.008, y=0.975, ha="left", fontsize=15, fontweight="600",
                 color=th["text"])
    ax.set_title("1,000 nodes per dataset (250 questions + 750 documents), "
                 "built from gold supporting facts and fetched Wikipedia links",
                 loc="left", fontsize=10, color=th["muted"], pad=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    fig.savefig(outfile, dpi=200, facecolor=th["surface"])
    plt.close(fig)
    return outfile


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(GRAPHDIR, "stats.json"), encoding="utf-8") as f:
        allstats = json.load(f)

    written = []
    for ds in DATASETS:
        G = load_graph(ds)
        s = allstats[ds]
        demo = pick_demo_subgraph(G, 100)
        dstats = {
            "nodes": demo.number_of_nodes(),
            "edges": demo.number_of_edges(),
            "components": nx.number_connected_components(demo),
        }
        demo_sub = (
            "A connected extract of the largest component, grown from its "
            "best-connected question and preferring questions at equal depth.\n"
            "Edges to the rest of that component are cut at the rim. "
            "The 14 highest-degree documents are labelled.")

        for mode in ("light", "dark"):
            written.append(fig_graph(
                G, ds, mode, "overview",
                f"{s['nodes']} nodes  |  {s['edges']} edges  |  "
                f"{s['components']} components  |  largest {s['largest_component']}"
                f" ({s['pct_in_largest']}%)  |  {s['isolated_nodes']} isolated",
                os.path.join(OUTDIR, f"{ds}_overview_1000_{mode}.png"),
                label_top=0, node_scale=1.0, figsize=(16, 10),
                title=f"{FULLNAME[ds]} - demo knowledge graph, {s['nodes']} nodes",
                subtitle="Every component drawn whole, then packed by size.\n"
                         "Each island is a set of questions and documents that "
                         "share no evidence and no link with the rest."))
            written.append(fig_graph(
                demo, ds, mode, "demo",
                f"{dstats['nodes']} nodes  |  {dstats['edges']} edges  |  "
                f"{dstats['components']} components  |  "
                f"drawn from the {s['nodes']}-node graph",
                os.path.join(OUTDIR, f"{ds}_demo_100_{mode}.png"),
                label_top=14, node_scale=3.4, figsize=(16, 9.5),
                title=f"{FULLNAME[ds]} - {dstats['nodes']}-node detail",
                subtitle=demo_sub))
        print(f"{ds:8} overview {s['nodes']} nodes / {s['edges']} edges  "
              f"detail {dstats['nodes']} nodes / {dstats['edges']} edges / "
              f"{dstats['components']} components")

    for mode in ("light", "dark"):
        written.append(structure_chart(
            allstats, mode,
            os.path.join(OUTDIR, f"structure_comparison_{mode}.png")))

    print(f"\n{len(written)} PNGs written to {os.path.relpath(OUTDIR, REPO)}")
    for w in sorted(written):
        print("  ", os.path.basename(w))


if __name__ == "__main__":
    main()
