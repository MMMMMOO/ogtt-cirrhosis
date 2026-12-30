# Private analysis input

The workflow starts **after** local case selection, chart review, quality control and de-identification. These clinical steps require access to institutional records and cannot be reconstructed from a numeric table. No chart export, linkage key or patient template with example observations is included.

## Cohort and outcome

The study used 119 adults, including 35 OGTT-positive participants. Inpatients and outpatients had physician-diagnosed cirrhosis, no known diabetes and no glucose-lowering therapy. Both fasting plasma glucose (FPG) and HbA1c were below the eligibility thresholds. All available measurements of the seven final predictors preceded the OGTT. The outcome was binary in the analysis data.

Use the original row order for the repeated stratified splits. Each row should represent a different person. The program checks dimensions, labels, age and glycemic thresholds. Institutional eligibility, units, test timing and unique participants must be verified separately. A successful input check does not verify clinical provenance.

## File format

Use a numeric UTF-8 CSV with a header or an XLSX workbook. The default sheet is `Cleaned_model_data`. Use `--sheet` to select a different sheet. In a controlled environment, supply only a prepared export. No identifiers, hospital numbers, dates, notes, direct identifiers or OGTT glucose values should be added. An optional unique integer research key named `study_id` can align bootstrap ordering. Exclude any linkage key. If absent, the bootstrap uses input order.

The [schema](../ogtt/data.py) maps English field names to the original column headers. Either naming convention is accepted. Never supply both aliases for the same field. Additional unknown columns fail validation. The legacy grouping field, if present, is ignored. Only the 96 allowlisted measurement fields can enter candidate selection. Neither outcome nor study ID enters the predictors.

### Core fields

All commands expect at least the nine fields below. Numeric laboratory values use the units in the supplementary tables. The code does not convert laboratory units.

| English field | Analysis definition | Use |
|---|---|---|
| `outcome` | 1 for 2-hour plasma glucose ≥11.1 mmol/L on the 75-g OGTT, otherwise 0 | Complete endpoint |
| `age` | Years, ≥18 | Final model |
| `hba1c` | Percent, <6.5 | Eligibility, comparators and final model |
| `fpg` | mmol/L, <7.0 | Eligibility and comparators |
| `conjugated_bilirubin` | µmol/L | Final model |
| `unconjugated_bilirubin` | µmol/L | Final model |
| `pdw` | Platelet distribution width, fL | Final model |
| `creatinine` | µmol/L | Final model |
| `anion_gap` | mmol/L | Final model |

Leave numeric missing entries blank. Data entry errors identified during local quality control should already have been set to missing. Do not impute, scale or clip across the full cohort. The outcome, age, HbA1c and FPG must be complete.

### Additional fields

For `descriptive`, also include `male` and `hypertension` (1 for yes, 0 for no), `child_pugh` (1, 2, 3 for A, B, C), `hemoglobin` and `albumin` (g/L), `platelets` (10⁹/L), `total_bilirubin` (µmol/L) and `inr` (ratio). Missing entries are allowed. Categorical percentages use the available denominator.

For `development`, `model-screen`, `missingness` and `all`, supply the full 96-column candidate matrix in addition to the outcome. See `COLUMNS` in the schema for the exact list. The schema restores the original headers and order for screening and tie breaking. Only a prepared table with the original coding can reproduce historical results. The synthetic example covers all input columns and is entirely generated in memory. Both the nested screen and the RF-RFE count curve require at least 30 surviving predictors per training partition. The commands stop if a partition does not meet this condition.

## Local handling

Keep both the input and output outside the source tree. The CLI checks resolved paths and refuses nonempty output directories. No per-person predictions, patient identifiers, input rows, row-level SHAP effects, fitted estimators or input paths are exported. Group counts, small strata, coefficients, fold-specific thresholds and curve coordinates may still be sensitive. Keep them in controlled storage and review any proposed release separately. Git ignore rules are an additional safeguard and do not control manual uploads.

