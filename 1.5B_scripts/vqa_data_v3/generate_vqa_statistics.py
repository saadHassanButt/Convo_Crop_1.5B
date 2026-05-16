"""
Build a VQA dataset summary dashboard: disease×severity matrix, split stats,
conversation-turn histogram, and question-theme distribution.

Reads all *.jsonl files in the dataset directory (train/valid/test).

Theme categories use ordered keyword/heuristic rules (extend THEME_RULES as needed).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# --- Disease / severity layout (matches common rice-VQA dashboards) ---
DISEASE_ORDER = ["blast", "blight", "brownspot", "healthy"]
DISEASE_LABELS = {"blast": "Blast", "blight": "Blight", "brownspot": "Brownspot", "healthy": "Healthy"}
SEVERITY_COLS = ["healthy", "mild", "moderate", "severe"]  # matrix columns before Total
SEVERITY_LABELS = {
    "healthy": "Healthy",
    "mild": "Mild",
    "moderate": "Moderate",
    "severe": "Severe",
}

# Column background colors (severity axis)
SEVERITY_BG = {
    "healthy": "#2ecc71",
    "mild": "#a9dfbf",
    "moderate": "#f9e79f",
    "severe": "#f5b7b1",
}

# Ordered theme rules: first matching pattern wins. Tune for your taxonomy.
THEME_RULES: list[tuple[str, list[str]]] = [
    (
        "Diagnosis",
        [
            r"\b(diagnosis|diagnose|identify)\b",
            r"\bwhat disease\b|\bwhich disease\b|\bname the disease\b",
            r"what is wrong|what's wrong|what is affecting",
            r"\bassess\b|\btell me what\b",
            r"type of infection|infection is on this",
            r"healthy or diseased|disease on this leaf|disease am i|disease is this|matches the pattern",
            r"diagnosis\?|disease\?",
        ],
    ),
    (
        "Management",
        [
            r"\b(treat|cure|spray|fungicide)\b",
            r"control measure|management recommend|what should i do|recommended control",
            r"how do i (manage|stop|treat)",
            r"medicine|product should i|chemical should|chemical name|exact treatment",
            r"prevent this|prevention|cultural practice|extension recommend",
        ],
    ),
    (
        "Economics",
        [
            r"\b(cost|economic|yield loss|money|justified economically|harvest\b|grain quality|investment)\b",
        ],
    ),
    (
        "Regional",
        [
            r"\b(punjab|pakistan|district|narowal|sialkot|gujranwala|hafizabad|regional|locally|this region|rice belt)\b",
        ],
    ),
    (
        "Variety",
        [
            r"\b(variety|varieties|cultivar|resistant variety|seed\b|change my seed|certified seed)\b",
        ],
    ),
    (
        "Visual",
        [
            r"\b(describe|look like|visual|pattern|lesion|marks\b|shape|colour|color|edges|centres|centers|damage pattern)\b",
        ],
    ),
    (
        "Scouting",
        [
            r"\b(scout|scouting|walk the field|check the|monitor|how often should i walk)\b",
        ],
    ),
    (
        "Mistakes",
        [
            r"\b(mistake|error|avoid|should i definitely not|not do right now|make this worse|common error)\b",
        ],
    ),
    (
        "Environment",
        [
            r"\b(weather|irrigation|water management|flood|dew|humidity|temperature|environment|canal water|wetness)\b",
        ],
    ),
    (
        "Pathogen",
        [
            r"\b(spread|spore|pathogen|fungus|conidia|inoculum|survive|magnaporthe|infected plant)\b",
        ],
    ),
    ("General", []),  # fallback
]


def _compile_theme_patterns() -> list[tuple[str, list[re.Pattern[str]]]]:
    out: list[tuple[str, list[re.Pattern[str]]]] = []
    for name, pats in THEME_RULES:
        if not pats:
            continue
        compiled = [re.compile(p, re.I) for p in pats]
        out.append((name, compiled))
    return out


_THEME_COMPILED = _compile_theme_patterns()


def extract_human_questions(record: dict) -> list[str]:
    """Plain text for each human turn (strip image token and field-context prefix)."""
    texts: list[str] = []
    for turn in record.get("conversations", []):
        if turn.get("from") != "human":
            continue
        v = turn.get("value", "")
        if "<image>" in v:
            v = v.split("<image>", 1)[-1].strip()
        if v.startswith("[") and "]" in v:
            end = v.find("]")
            v = v[end + 1 :].strip()
        texts.append(v)
    return texts


def word_count(text: str) -> int:
    return len(text.split())


def classify_theme(q: str) -> str:
    t = q.strip()
    if not t:
        return "General"
    for theme, patterns in _THEME_COMPILED:
        if any(p.search(t) for p in patterns):
            return theme
    return "General"


def load_records(data_dir: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(data_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def build_disease_severity_matrix(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        d = (r.get("disease") or "").strip().lower()
        s = (r.get("severity") or "").strip().lower()
        rows.append({"disease": d, "severity": s})
    df = pd.DataFrame(rows)
    matrix = pd.crosstab(df["disease"], df["severity"])
    # Ensure all disease rows / severity cols exist
    for dis in DISEASE_ORDER:
        if dis not in matrix.index:
            matrix.loc[dis] = 0
    for sev in SEVERITY_COLS:
        if sev not in matrix.columns:
            matrix[sev] = 0
    matrix = matrix.reindex(index=DISEASE_ORDER, columns=[c for c in SEVERITY_COLS if c in matrix.columns])
    for c in SEVERITY_COLS:
        if c not in matrix.columns:
            matrix[c] = 0
    matrix = matrix[SEVERITY_COLS]
    matrix = matrix.astype(int)
    matrix["Total"] = matrix.sum(axis=1)
    return matrix


def dataset_statistics(records: list[dict]) -> list[tuple[str, str]]:
    split_counts = Counter((r.get("split") or "unknown").lower() for r in records)
    train_n = split_counts.get("train", 0)
    valid_n = split_counts.get("valid", 0)
    test_n = split_counts.get("test", 0)
    total_samples = len(records)

    all_questions: list[str] = []
    theme_counts: Counter[str] = Counter()
    turn_counts: Counter[int] = Counter()

    for r in records:
        qs = extract_human_questions(r)
        turn_counts[len(qs)] += 1
        for q in qs:
            all_questions.append(q)
            theme_counts[classify_theme(q)] += 1

    n_q = len(all_questions)
    avg_words = sum(word_count(q) for q in all_questions) / n_q if n_q else 0.0
    unique_diseases = len({(r.get("disease") or "").lower() for r in records})

    stats = [
        ("Total VQA Samples", f"{total_samples:,}"),
        ("Training Set", f"{train_n:,}"),
        ("Validation Set", f"{valid_n:,}"),
        ("Test Set", f"{test_n:,}"),
        ("Total Questions", f"{n_q:,}"),
        ("Average Words per Question", f"{avg_words:.2f}"),
        ("Total Q&A Pairs", f"{n_q:,}"),
        ("Unique Diseases", str(unique_diseases)),
    ]
    return stats, turn_counts, theme_counts, n_q


def plot_dashboard(
    matrix: pd.DataFrame,
    stats_rows: list[tuple[str, str]],
    turn_counts: Counter[int],
    theme_counts: Counter[str],
    total_questions: int,
    out_path: Path,
    dpi: int,
) -> None:
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("VQA Dataset Statistics Summary", fontsize=16, fontweight="bold", y=0.98)

    # --- Top left: heatmap-style matrix ---
    ax_m = fig.add_axes([0.07, 0.52, 0.42, 0.38])
    ax_m.axis("off")
    ax_m.set_title("Disease × Severity Distribution Matrix", fontsize=11, fontweight="bold", pad=8)

    data_cols = [c for c in matrix.columns if c != "Total"]
    col_labels = [SEVERITY_LABELS[c] for c in data_cols] + ["Total"]
    row_labels = [DISEASE_LABELS[d] for d in matrix.index]

    table_data: list[list[str]] = []
    for i, dis in enumerate(matrix.index):
        row_vals = [str(int(matrix.loc[dis, c])) for c in data_cols]
        row_vals.append(str(int(matrix.loc[dis, "Total"])))
        table_data.append(row_vals)

    tb = ax_m.table(
        cellText=table_data,
        rowLabels=row_labels,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1.15, 1.35)

    for (row, col), cell in tb.get_celld().items():
        if row == 0 or col == 0:
            cell.set_facecolor("#ecf0f1")
            cell.set_text_props(fontweight="bold")
            continue
        # Data cells: color by severity column
        sev_idx = col - 1
        if sev_idx < len(data_cols):
            sev = data_cols[sev_idx]
            cell.set_facecolor(SEVERITY_BG.get(sev, "#ffffff"))
        else:
            cell.set_facecolor("#dde4e6")

    # --- Top right: dataset stats ---
    ax_s = fig.add_axes([0.56, 0.52, 0.38, 0.38])
    ax_s.axis("off")
    ax_s.set_title("Dataset Statistics", fontsize=11, fontweight="bold", pad=8)
    stat_tb = ax_s.table(
        cellText=[[k, v] for k, v in stats_rows],
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="left",
    )
    stat_tb.auto_set_font_size(False)
    stat_tb.set_fontsize(9)
    stat_tb.scale(1.05, 1.5)
    for (row, col), cell in stat_tb.get_celld().items():
        if row == 0:
            cell.set_facecolor("#3498db")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#ebf5fb" if row % 2 == 1 else "#ffffff")

    # --- Bottom left: turns bar chart ---
    ax_b = fig.add_axes([0.09, 0.08, 0.40, 0.34])
    turns = list(range(1, 8))
    counts = [turn_counts.get(t, 0) for t in turns]
    bars = ax_b.bar(turns, counts, color="#3498db", edgecolor="#2980b9")
    ax_b.set_xlabel("Number of Conversation Turns")
    ax_b.set_ylabel("Number of Samples")
    ax_b.set_title("Conversation Turn Distribution", fontsize=11, fontweight="bold")
    ax_b.set_xticks(turns)
    for bar, c in zip(bars, counts):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(c),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # --- Bottom right: theme table ---
    ax_t = fig.add_axes([0.54, 0.06, 0.42, 0.38])
    ax_t.axis("off")
    ax_t.set_title("VQA Question Themes Distribution", fontsize=11, fontweight="bold")

    theme_order = [
        "Diagnosis",
        "Management",
        "General",
        "Regional",
        "Variety",
        "Visual",
        "Scouting",
        "Mistakes",
        "Environment",
        "Pathogen",
        "Economics",
    ]
    rows_theme: list[list[str]] = []
    for th in theme_order:
        cnt = theme_counts.get(th, 0)
        pct = (100.0 * cnt / total_questions) if total_questions else 0.0
        rows_theme.append([th, str(cnt), f"{pct:.1f}%"])

    rows_theme.append(["TOTAL", str(total_questions), "100.0%" if total_questions else "0.0%"])

    th_tb = ax_t.table(
        cellText=rows_theme,
        colLabels=["Question Theme", "Count", "Percentage"],
        loc="upper center",
        cellLoc="center",
    )
    th_tb.auto_set_font_size(False)
    th_tb.set_fontsize(9)
    th_tb.scale(1.05, 1.35)
    for (row, col), cell in th_tb.get_celld().items():
        if row == 0:
            cell.set_facecolor("#3498db")
            cell.set_text_props(color="white", fontweight="bold")
        elif row == len(rows_theme):
            cell.set_facecolor("#aed6f1")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor("#ebf5fb" if row % 2 == 1 else "#ffffff")

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="VQA dataset statistics dashboard")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Folder containing train_vqa.jsonl, valid_vqa.jsonl, test_vqa.jsonl",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path (.png or .pdf). Default: <data-dir>/vqa_dataset_statistics.png",
    )
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    out = args.output or (data_dir / "vqa_dataset_statistics.png")
    out = out.resolve()

    records = load_records(data_dir)
    if not records:
        raise SystemExit(f"No JSONL records found under {data_dir}")

    matrix = build_disease_severity_matrix(records)
    stats_rows, turn_counts, theme_counts, n_q = dataset_statistics(records)

    plot_dashboard(matrix, stats_rows, turn_counts, theme_counts, n_q, out, args.dpi)

    # Console summary
    print(f"Loaded {len(records)} samples from {data_dir}")
    print(f"Wrote figure to {out}")
    print("\nDisease x Severity (with row totals):")
    print(matrix.to_string())
    print("\nTurn distribution:", dict(sorted(turn_counts.items())))


if __name__ == "__main__":
    main()
