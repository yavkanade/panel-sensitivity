import argparse
import json
from pathlib import Path
from . import analyze, review, screen
def render(r):
    if "change_witnesses" in r:
        counts = r["outside_reads"]
        return "\n".join(
            [
                f"Reference leaders: {', '.join(r['winners'])}",
                f"{len(r['flagged_studies'])} of {r['studies']} studies need review | {len(r['change_witnesses'])} can change leaders | {len(r['undefined_witnesses'])} can invalidate AUROC",
                f"Outside study reads: {counts['requested']} of {counts['full']} for {counts['readers']} outside reader(s)",
                "Study indices (zero-based): "
                + (", ".join(map(str, r["flagged_studies"])) or "none"),
                "Scope: one reader on one study at a time. These are possible changes, not observed outcomes.",
            ]
        )
    if "panel_swaps" not in r:
        a = r["study_swaps"]
        return "\n".join(
            [
                f"{r['outside_reads']} outside study reads | {a['evaluated']} swaps evaluated | {a['total'] - a['evaluated']} ruled out by screening",
                f"{a['changed']} changed leader sets / {a['total'] - a['undefined']} defined ({a['undefined']} undefined)",
                f"{len(a['pivotal_studies'])} pivotal studies",
            ]
        )
    lines = [f"{r['studies']} studies | {r['tasks']} tasks | leaders: {', '.join(r['winners'])}"]
    for name, auc in sorted(r["macro_auc"].items(), key=lambda t: -t[1]):
        lines.append(f"  {name}  {auc:.6f}")
    for key in ("panel_swaps", "study_swaps"):
        a = r[key]
        lines.append(
            f"{key}: {a['changed']} changed leader sets / {a['total'] - a['undefined']} defined ({a['undefined']} undefined)"
        )
    s = r["study_swaps"]
    lines.append(
        f"{s['labels_changed']} substitutions changed labels | {len(s['pivotal_studies'])} pivotal studies"
    )
    if "all_panels" in r:
        a = r["all_panels"]
        lines.append(f"{a['total']} panels, {a['undefined']} undefined")
        for row in a["outcomes"]:
            lines.append(f"  {', '.join(row['winners'])}  {row['count']}")
    return "\n".join(lines)
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Test macro-AUROC sensitivity to reader replacement."
    )
    parser.add_argument("input", type=Path, help="JSON object with scores, votes and panel")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--screen",
        action="store_true",
        help="Plan which studies to send out using reference votes only",
    )
    group.add_argument(
        "--review",
        type=Path,
        metavar="VOTES.json",
        help="Check outside votes for exactly the flagged studies",
    )
    parser.add_argument(
        "--outside-readers",
        type=int,
        help="Number of outside readers to budget for with --screen (default 1)",
    )
    group.add_argument(
        "--all-panels", action="store_true", help="Also enumerate up to 10,000 panels"
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable details")
    a = parser.parse_args(argv)
    if a.outside_readers is not None and not a.screen:
        parser.error("--outside-readers needs --screen")
    try:
        d = json.loads(a.input.read_text(encoding="utf-8-sig"))
        if not isinstance(d, dict):
            raise ValueError("Input must be a JSON object")
        if a.screen:
            result = screen(
                d["scores"],
                d["votes"],
                d.get("panel"),
                outside_readers=1 if a.outside_readers is None else a.outside_readers,
            )
        elif a.review is not None:
            outside = json.loads(a.review.read_text(encoding="utf-8-sig"))
            result = review(d["scores"], d["votes"], d.get("panel"), outside_votes=outside)
        else:
            result = analyze(d["scores"], d["votes"], d["panel"], all_panels=a.all_panels)
    except (KeyError, ValueError, TypeError, OSError, OverflowError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False) if a.json else render(result))
if __name__ == "__main__":
    main()
