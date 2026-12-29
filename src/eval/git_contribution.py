"""Generate the Git Contribution Report table (CSV + Markdown) and weekly commits chart.

Required by Project Brief (p. 7):
  "each milestone report includes a table generated from the git history with every member's
   commits, active days, code lines added and removed (.py, .sh, .yaml, .yml, .toml, .cfg and
   .ini files; notebooks and other files, such as JSON files, split index files and CSV results,
   listed separately), and main files, plus a chart of weekly commits per member. Include the
   command or script that produced them."

Usage:
  PYTHONPATH=src python -m eval.git_contribution --repo . --output-dir results
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

CODE_EXTS = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
NOTEBOOK_EXTS = {".ipynb"}


def parse_git_history(repo_dir: Path) -> dict[str, dict]:
    """Parse `git log --numstat` across all commits in `repo_dir`."""
    cmd = [
        "git",
        "-C",
        str(repo_dir),
        "log",
        "--no-merges",
        "--date=short",
        "--pretty=format:COMMIT\t%H\t%an\t%ae\t%ad",
        "--numstat",
    ]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")

    members: dict[str, dict] = defaultdict(
        lambda: {
            "commits": 0,
            "active_days": set(),
            "weeks": Counter(),
            "code_added": 0,
            "code_removed": 0,
            "nb_added": 0,
            "nb_removed": 0,
            "other_added": 0,
            "other_removed": 0,
            "file_touches": Counter(),
        }
    )

    cur_author: str | None = None
    for line in out.splitlines():
        if line.startswith("COMMIT\t"):
            parts = line.split("\t")
            _, _sha, author, _email, date_str = parts[:5]
            cur_author = author
            m = members[author]
            m["commits"] += 1
            m["active_days"].add(date_str)
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            iso_year, iso_week, _ = dt.isocalendar()
            m["weeks"][f"{iso_year}-W{iso_week:02d}"] += 1
        elif cur_author and "\t" in line:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            add_s, rem_s, fpath = parts[0], parts[1], parts[2]
            add_n = int(add_s) if add_s.isdigit() else 0
            rem_n = int(rem_s) if rem_s.isdigit() else 0
            ext = Path(fpath).suffix.lower()
            m = members[cur_author]
            m["file_touches"][fpath] += add_n + rem_n + 1
            if ext in CODE_EXTS:
                m["code_added"] += add_n
                m["code_removed"] += rem_n
            elif ext in NOTEBOOK_EXTS:
                m["nb_added"] += add_n
                m["nb_removed"] += rem_n
            else:
                m["other_added"] += add_n
                m["other_removed"] += rem_n

    return dict(members)


def write_contribution_report(members: dict[str, dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "contribution_report.csv"
    md_path = output_dir / "contribution_report.md"

    fields = [
        "member",
        "commits",
        "active_days",
        "code_added",
        "code_removed",
        "notebooks_added",
        "notebooks_removed",
        "other_added",
        "other_removed",
        "main_files",
    ]
    rows = []
    for name in sorted(members.keys(), key=lambda k: -members[k]["commits"]):
        m = members[name]
        top_files = ", ".join(f for f, _ in m["file_touches"].most_common(5))
        rows.append(
            {
                "member": name,
                "commits": m["commits"],
                "active_days": len(m["active_days"]),
                "code_added": m["code_added"],
                "code_removed": m["code_removed"],
                "notebooks_added": m["nb_added"],
                "notebooks_removed": m["nb_removed"],
                "other_added": m["other_added"],
                "other_removed": m["other_removed"],
                "main_files": top_files,
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    md = [
        "# Git Contribution Report",
        "",
        "| Member | Commits | Active Days | Code (+ / -) | Notebooks (+ / -) | Other (+ / -) | Main Files |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        md.append(
            f"| {r['member']} | {r['commits']} | {r['active_days']} | "
            f"+{r['code_added']} / -{r['code_removed']} | "
            f"+{r['notebooks_added']} / -{r['notebooks_removed']} | "
            f"+{r['other_added']} / -{r['other_removed']} | {r['main_files']} |"
        )
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # Plot weekly commits per member
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        all_weeks = sorted({w for m in members.values() for w in m["weeks"].keys()})
        if all_weeks:
            fig, ax = plt.subplots(figsize=(max(7, len(all_weeks) * 1.1), 4.5))
            x = np.arange(len(all_weeks))
            bottom = np.zeros(len(all_weeks))
            for name in sorted(members.keys()):
                vals = np.array([members[name]["weeks"].get(w, 0) for w in all_weeks])
                ax.bar(x, vals, bottom=bottom, label=name)
                bottom += vals
            ax.set_xticks(x)
            ax.set_xticklabels(all_weeks, rotation=45, ha="right")
            ax.set_ylabel("Commits")
            ax.set_title("Weekly Commits per Member")
            ax.legend(fontsize=8.5)
            ax.grid(axis="y", alpha=0.3)
            figs_dir = output_dir / "figures"
            figs_dir.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(figs_dir / "weekly_commits_per_member.png", dpi=170, bbox_inches="tight")
            plt.close(fig)
    except ImportError:
        print("[warn] matplotlib not installed; skipped weekly_commits_per_member.png")


def parse_github_history(repo_slug: str, gh_bin: str = "gh") -> dict[str, dict]:
    """Parse commit history directly from GitHub REST API via `gh api` (when local git is unavailable)."""
    raw_list = subprocess.check_output(
        [gh_bin, "api", "--paginate", f"repos/{repo_slug}/commits?per_page=100"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    commits = json.loads(raw_list)
    members: dict[str, dict] = defaultdict(
        lambda: {
            "commits": 0,
            "active_days": set(),
            "weeks": Counter(),
            "code_added": 0,
            "code_removed": 0,
            "nb_added": 0,
            "nb_removed": 0,
            "other_added": 0,
            "other_removed": 0,
            "file_touches": Counter(),
        }
    )

    for c in commits:
        if len(c.get("parents") or []) > 1:
            continue  # match --no-merges
        sha = c["sha"]
        detail_raw = subprocess.check_output(
            [gh_bin, "api", f"repos/{repo_slug}/commits/{sha}"],
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        detail = json.loads(detail_raw)
        commit_info = detail.get("commit", {})
        author_info = commit_info.get("author", {})
        author = author_info.get("name") or (detail.get("author") or {}).get("login") or "unknown"
        date_str = str(author_info.get("date", ""))[:10]
        m = members[author]
        m["commits"] += 1
        if date_str:
            m["active_days"].add(date_str)
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            iso_year, iso_week, _ = dt.isocalendar()
            m["weeks"][f"{iso_year}-W{iso_week:02d}"] += 1

        for f in detail.get("files") or []:
            fpath = f.get("filename", "")
            add_n = int(f.get("additions", 0))
            rem_n = int(f.get("deletions", 0))
            ext = Path(fpath).suffix.lower()
            m["file_touches"][fpath] += add_n + rem_n + 1
            if ext in CODE_EXTS:
                m["code_added"] += add_n
                m["code_removed"] += rem_n
            elif ext in NOTEBOOK_EXTS:
                m["nb_added"] += add_n
                m["nb_removed"] += rem_n
            else:
                m["other_added"] += add_n
                m["other_removed"] += rem_n

    return dict(members)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate git contribution table and weekly commit chart.")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--github-repo", default=None, help="Optional GitHub owner/repo slug (uses `gh api` if local git is absent)")
    p.add_argument("--gh-bin", default="gh", help="Path to GitHub CLI executable")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    args = p.parse_args(argv)

    if args.github_repo:
        members = parse_github_history(args.github_repo, gh_bin=args.gh_bin)
    else:
        members = parse_git_history(args.repo)
    write_contribution_report(members, args.output_dir)
    print(f"Wrote contribution report for {len(members)} member(s) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
