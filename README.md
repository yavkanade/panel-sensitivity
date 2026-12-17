# panel-sensitivity

**Would the same model lead if you replaced one reader?**

In a [replay of the CheXpert benchmark](#reproduce-a-published-benchmark-setup), replacing one reader across all 500 studies changed the leading model in **11 of 15** possible swaps. Replacing one reader on a single study changed the leader in **12 of 7,500** swaps. Just **three studies** accounted for all 12 changes.

For a fixed set of predictions, replace one panel member across all studies, then on just one study at a time. The tool reports changes to the set of models tied for first by macro-average AUROC. It can also check every panel of the same size.

## Try a small example

Use Python 3.11 or later. The synthetic example runs locally without a dataset download.

~~~sh
git clone https://github.com/yavkanade/panel-sensitivity.git
cd panel-sensitivity
python -m pip install .
panel-sensitivity examples/panel.json --all-panels
panel-sensitivity examples/panel.json --json
python -m unittest discover -s tests -v
~~~

The [synthetic example](examples/walkthrough.ipynb) has eight studies, five readers, two tasks and three models. Blue leads on the reference panel. Four of six whole-panel swaps change the leader. Thirteen of 48 single-study swaps do so, concentrated in four studies.

## Supply your own votes

~~~python
import json
from pathlib import Path
from panel_sensitivity import analyze
data = json.loads(Path("examples/panel.json").read_text())
result = analyze(**data, all_panels=True)
print(result["study_swaps"]["pivotal_studies"])
~~~

- `scores` maps model names to finite study-by-task matrices. Higher scores indicate a positive label.
- `votes` maps readers to binary matrices in exactly the same study and task order.
- `panel` lists an odd number of distinct readers. At least one reader must remain outside.

Use consistent study identifiers and column names when preparing the matrices. A swap replaces one reader's votes on **all tasks** for the specified study or for the full cohort. Indices in the JSON output start at zero. Full enumeration defaults to a 10,000-panel cap.

## Reproduce a published benchmark setup

Download the [CheXpert test-set labels ZIP](https://github.com/rajpurkarlab/cheXpert-test-set-labels/archive/a03eb3438ca55c28eb4379dd0dd09e3b38c0c414.zip) from the [Rajpurkar Lab repository](https://github.com/rajpurkarlab/cheXpert-test-set-labels). Pass the downloaded file to

~~~sh
python examples/chexpert.py path/to/labels.zip
~~~

The script aligns the 500 studies and 14 label columns by name, checks the five-reader majority against the supplied labels, and compares ten sets of predictions on the five competition tasks. The package includes only synthetic example data. CheXpert labels, identifiers, images and model predictions stay outside the repository. The following counts come from rerunning this analysis on the linked data.

| Intervention | Observed result |
|---|---:|
| Reference leader, ngango3 | 0.927662 mean AUROC |
| Five-reader panels retaining that leader | 8 / 56 |
| Whole-panel swaps changing the leader | 11 / 15 |
| Single-study swaps changing any label | 1,488 / 7,500 |
| Single-study swaps changing the leader | 12 / 7,500 |
| Studies accounting for those 12 changes | 3 / 500 |

## How to read the output

The implementation doubles average ranks to count tied scores exactly. For a task with `p` positives among `n` studies, AUROC equals `(sum of doubled positive ranks − p(p+1)) / (2p(n−p))`. A one-study change updates only the affected rank sums and class counts. Integer common denominators preserve exact ties when comparing task averages.

A change means any change in the full set of co-leaders. A single-class reference task stops the analysis. Substitutions that produce a single-class task are reported separately as undefined and excluded from the displayed denominator. Counts describe these readers, models and studies. They do not estimate population probabilities, establish clinical superiority or identify which reader is correct.

[MIT license](LICENSE). AI was heavily used in the development of this software.
