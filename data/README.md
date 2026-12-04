# Prepare the datasets

Run the following commands from the repository root in the [project environment](../README.md#1-install-dependencies). The preparation script downloads the three source CSVs from the [RuleCleaner dataset release](https://zenodo.org/records/15589178). The first command also downloads the NLTK `words` and `stopwords` corpora.

```sh
python -m project.prepare_data --dataset sms
python -m project.prepare_data --dataset agnews --skip-nltk
python -m project.prepare_data --dataset imdb --skip-nltk
```

| Task | Author CSV | Prepared file | Labels (0 / 1) | Source rows | Rows after cleaning |
|---|---|---|---|---:|---:|
| SMS | `spam.csv` | `data/sms.csv` | Ordinary / spam | 5,572 | 5,499 |
| AG News | `agnews.csv` | `data/agnews.csv` | Sci/Tech / business | 60,000 | 60,000 |
| IMDb | `imdb.csv` | `data/imdb.csv` | Negative / positive | 50,000 | 50,000 |

## Use a local copy

Download `RuleCleanerDatasets.zip` from the same release and extract the `RuleCleanerDatasets/` folder at the repository root. Supply the files explicitly:

```sh
python -m project.prepare_data --dataset sms --author-file RuleCleanerDatasets/spam.csv
python -m project.prepare_data --dataset agnews --author-file RuleCleanerDatasets/agnews.csv --skip-nltk
python -m project.prepare_data --dataset imdb --author-file RuleCleanerDatasets/imdb.csv --skip-nltk
```

## Check the prepared inputs

Preparation validates each source file against its expected size and checksum, preserves the authors' row order and text, and writes a manifest alongside each CSV. The manifests record the label mapping, row counts and hashes. [SMS](sms_manifest.json) · [AG News](agnews_manifest.json) · [IMDb](imdb_manifest.json)

Cleaning and the grouped train/test split happen when an experiment starts. Identical cleaned texts stay on the same side of a split. IMDb's original fold is preserved in `author_fold`; the course experiments use the same grouped splitting procedure for all three tasks. For a particular run, use its `split.json` to match train/test IDs to the prepared CSV.
