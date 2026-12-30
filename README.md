# OGTT prioritization in cirrhosis

Analysis code for **Prioritizing patients with cirrhosis for oral glucose tolerance testing: A clinical prediction model**.

This project examines which adults with cirrhosis and glycemic markers below diabetes diagnostic thresholds to prioritize for oral glucose tolerance testing (OGTT). The endpoint is a 2-hour plasma glucose concentration of at least 11.1 mmol/L during a 75-g OGTT in the same assessment episode. The study evaluates test prioritization in one retrospective cohort. It does not establish future diabetes incidence or clinical effectiveness.

**No participant data, fitted models, individual predictions or analysis outputs are distributed.** The example generates artificial inputs in memory. Reproducing the reported estimates requires the approved, prepared cohort. Requests for de-identified data should be directed to the corresponding author and are subject to institutional approval. Do not send data through GitHub issues or pull requests.

## Run a demonstration

Use CPython 3.11 in a clean environment. The reference run used Python 3.11.11. From the directory containing this README, create an environment and activate it.

```sh
python -m venv .venv
```

On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On Linux or macOS, use `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m ogtt --demo --analysis main --plots --output ../demo-main
```

The first example fits the fixed models and selects referral thresholds within training folds. To check the full input schema without fitting, run the first command below. The next two commands run the nested screen alone and all six stages with color figures, respectively. Both include the full grid and can take several hours. Choose one if you need a single set of results.

```sh
python -m ogtt --demo --analysis all --check-only
python -m ogtt --demo --analysis model-screen --jobs 2 --output ../demo-screen
python -m ogtt --demo --analysis all --jobs 2 --color --output ../demo-all
```

Each run needs an empty or new output directory outside the repository. The demonstration uses 160 artificial rows and a separate random data generator. Its distributions, events and scores have no clinical meaning. The images are labeled and `run.json` identifies synthetic runs. Results from the demonstration should not be compared with manuscript estimates.

## Reproduce the manuscript with authorized inputs

[Input specification](docs/input.md) lists eligibility assumptions, supported fields, units and the prior data preparation. The starting point is a numeric analysis table with one record per participant. Keep it outside the repository. Check the input before fitting.

```sh
python -m ogtt --input ../private/cohort.xlsx --analysis all --check-only
python -m ogtt --input ../private/cohort.xlsx --analysis all --plots --output ../private/run-01
```

The commands also accept a UTF-8 CSV. For the seven-predictor comparison with only the core fields, choose `--analysis main`. Run `python -m ogtt --help` for all options. If worker processes are unavailable, keep the default of one worker.

| Analysis | Purpose |
|---|---|
| `fixed` | Fixed seven predictors, three glycemic comparators, bootstrap intervals, calibration, decision curves, global linear SHAP and HbA1c removal |
| `thresholds` | Screening and Youden cutoffs chosen inside each training set, with held-out referral counts |
| `main` | Both of the above |
| `descriptive` | Baseline characteristics, missingness rates, grouped distributions and Spearman correlations |
| `missingness` | Diagnostic comparison using missingness indicators alone |
| `development` | Training-fold predictor ranking, counts 1–30, selection stability and class weighting |
| `model-screen` | Nested five-fold selection of 1–30 predictors for each of 20 ranking and classifier pairs, joint selection among all 600 configurations and a matched 1–7 sensitivity analysis |
| `all` | All six stages |

The nested screen uses 50 outer training sets and five inner folds per outer set. It evaluates 600 configurations in each of 300 partitions. Identical ordered predictor prefixes share fits. The unit tests use synthetic scores for this large grid to test selection and pooling quickly. The command line always fits the actual classifiers.

## Interpret results

The final logistic regression uses HbA1c, conjugated and unconjugated bilirubin, platelet distribution width, creatinine, age and anion gap. Fasting plasma glucose is used for eligibility and comparator models. The seven predictor identities were chosen using the development cohort. Performance conditional on these identities can be optimistic.

| Internal estimate in the study cohort | AUC | Average precision | Brier score |
|---|---:|---:|---:|
| Joint selection of method, classifier and count within training folds | 0.858 | 0.764 | 0.130 |
| RF-RFE and logistic regression with count selected within training folds | 0.887 | 0.803 | 0.116 |
| Fixed seven predictors, mean across repeats | 0.923 | 0.847 | 0.099 |
| Seven predictors selected anew in training folds | 0.891 | 0.796 | 0.116 |
| Fixed seven predictors, patient-averaged probabilities | 0.928 | 0.851 | 0.097 |

The nested screening strategy yielded mean sensitivity of 91.7% and specificity of 69.0%. These are resampling estimates. The study provides no externally validated cutoff for clinical use.

See the [analysis guide](docs/analysis.md) for seeds, denominators, figure coverage and table names. Keep all run directories private. The command writes summary files and optional plots, but even aggregate outputs from small cohorts require disclosure review. The repository contains no clinical deployment service.

