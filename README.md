# panel-sensitivity

**Which studies need another reader to check whether the leading model can change?**

For a fixed set of model scores and an odd panel of readers, `screen` finds every study where replacing one reader on that study could change the models tied for first by macro-average AUROC or make AUROC undefined. It needs only the reference votes. `review` then checks the outside readers’ actual votes on those studies.

In a [retrospective CheXpert replay](#reproduce-a-published-benchmark-setup), the screen flagged **10 of 500 studies**. With three outside readers, **30 additional study reads** recovered all 12 changes found using 1,500 additional reads. Changing the reference panel changed that workload substantially.

## Try the two steps

Use Python 3.11 or later. The [walkthrough](examples/walkthrough.ipynb) and the commands below use synthetic data.

~~~sh
git clone https://github.com/yavkanade/panel-sensitivity.git
cd panel-sensitivity
python -m pip install .
panel-sensitivity examples/reference.json --screen --outside-readers 2
panel-sensitivity examples/reference.json --review examples/outside.json
~~~

1. Start with [reference.json](examples/reference.json). The screen requests studies `1, 2, 4, 5, 7` from each of two outside readers. Add `--json` to see a hypothetical replacement vote for each possible change.
2. Supply [outside.json](examples/outside.json). The review finds 13 changes among 48 possible single-study substitutions, concentrated in four studies. The fifth flagged study could have mattered with different votes.

If you already have all votes, `analyze` also checks whole-panel replacements and can enumerate all panels of the original size.

~~~sh
panel-sensitivity examples/panel.json --all-panels
python -m unittest discover -s tests -v
~~~

In this example, Blue leads on the reference panel. Four of six whole-panel replacements change the leader. A whole-panel replacement can matter even when no single study can change the result on its own.

## Supply your own votes

~~~python
import json
from pathlib import Path
from panel_sensitivity import screen, review
reference = json.loads(Path("examples/reference.json").read_text())
plan = screen(**reference, outside_readers=2)
print(plan["flagged_studies"], plan["outside_reads"])
outside = json.loads(Path("examples/outside.json").read_text())
result = review(**reference, outside_votes=outside)
print(result["study_swaps"]["pivotal_studies"])
~~~

- `scores` maps model names to finite study-by-task matrices. Higher scores indicate a positive label.
- `votes` maps readers to binary matrices in the same study and task order. Keep model scores, row order, tasks and reference votes fixed between steps.
- `panel` names an odd number of distinct reference readers. For `screen` and `review`, omitting it uses every reader in `votes`. For `analyze`, specify the panel and include at least one outside reader in `votes`.
- `outside_votes` maps each outside reader to a dictionary like `{"1": [0, 1], "2": [1, 1]}`. Supply exactly the flagged zero-based indices and one vote per task. If no studies are flagged, supply an empty dictionary for each reader. `outside_readers` affects only the planned count of reads.

One read covers one study and all its tasks. A single-study swap replaces one reader’s complete vote vector on that study. A change means any difference in the full set of co-leaders, including a tie appearing or breaking. A single-class reference task stops the analysis. A replacement that makes a task single-class is reported separately as undefined and excluded from the displayed denominator.

## Reproduce a published benchmark setup

Download the [CheXpert test-set labels ZIP](https://github.com/rajpurkarlab/cheXpert-test-set-labels/archive/a03eb3438ca55c28eb4379dd0dd09e3b38c0c414.zip) from the [Rajpurkar Lab repository](https://github.com/rajpurkarlab/cheXpert-test-set-labels). Run the screen alone, compare it against the full archive, or reproduce the full panel analysis.

~~~sh
python examples/chexpert.py path/to/labels.zip --screen
python examples/chexpert.py path/to/labels.zip --check-screen
python examples/chexpert.py path/to/labels.zip
~~~

The script aligns 500 studies and 14 label columns by name, verifies the five-reader majority against the supplied labels, and compares ten sets of predictions on the five competition tasks. The screen runs before the script reads any outside votes. The package includes only synthetic data.

| Reference panel replay | Result |
|---|---:|
| Reference leader, ngango3 | 0.927662 mean AUROC |
| Five-reader panels retaining that leader | 8 / 56 |
| Whole-panel swaps changing the leader | 11 / 15 |
| Single-study swaps changing any label, full audit only | 1,488 / 7,500 |
| Studies flagged before outside votes | 10 / 500 |
| Single-study swaps evaluated after screening | 150 / 7,500 |
| Single-study swaps changing the leader, both audits | 12 / 7,500 |
| Studies accounting for all 12 changes | 3 / 500 |

The 30 versus 1,500 comparison counts only additional reads. Both audits start with 2,500 reference reads. Including those gives 2,530 versus 4,000. The archive already contained all votes, so this replay measures no prospective cost or time savings.

As a sensitivity check, `--check-screen` repeats the comparison on all 15 panels obtained by replacing one reference reader across the cohort. The screened and full audits agreed on every leader change and undefined event. The number of flagged studies ranged from **0 to 189** across those panels. All comparisons reuse the same archive.

## Why a study can be skipped

Removing one reader leaves an even number of voters. Only tasks tied among the remaining voters can change majority. The screen first checks whether flipping any such task would leave only one class. It then considers the flips that keep AUROC defined.

Fix one current leader as a reference. For each other model, the margin against that leader is a sum of task contributions divided by the number of tasks. For a challenger, the largest attainable margin comes from taking every allowed flip with a positive gain. Reaching zero is enough to change the leader set. For an existing co-leader, any single nonzero gain or loss breaks its tie with the reference. If neither event is possible and no task can become undefined, the study can be skipped.

The implementation uses doubled average ranks to handle tied scores. With `p` positives among `n` studies, task AUROC equals `(sum of doubled positive ranks − p(p+1)) / (2p(n−p))`. A flip updates that sum and the class count. Exact rational comparisons preserve ties. The screen does not enumerate all binary vote vectors.

The screen allows any binary vector across tasks. Constraints linking tasks can make the list conservative. Skipped studies can still change individual labels or AUROC values. The guarantee covers one reader on one study at a time, with fixed predictions and majority labels. It does not extend to simultaneous changes, whole-panel swaps, other metrics, clinical quality or population performance. Full panel enumeration defaults to a 10,000-panel cap.

## If the panel also selected the finalists

Changing a panel can change which candidates advance. [Reselect Audit](https://github.com/yavkanade/reselect-audit) shows how to repeat selection and evaluation separately. [Evaluation Controls](https://github.com/yavkanade/eval-controls) checks whether two text-model evaluations scored the same bytes and used comparable energy budgets.

[MIT license](LICENSE). AI was heavily used in the development of this software.
