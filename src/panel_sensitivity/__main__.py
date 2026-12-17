import argparse
import json
from pathlib import Path
from . import analyze
def render(r):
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
    parser.add_argument(
        "--all-panels", action="store_true", help="Also enumerate up to 10,000 panels"
    )
    parser.add_argument(
        "--json", action="store_true", help="Show all changed and undefined substitutions"
    )
    a = parser.parse_args(argv)
    try:
        d = json.loads(a.input.read_text(encoding="utf-8-sig"))
        result = analyze(d["scores"], d["votes"], d["panel"], all_panels=a.all_panels)
    except (KeyError, ValueError, TypeError, OSError, OverflowError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False) if a.json else render(result))
if __name__ == "__main__":
    main()
