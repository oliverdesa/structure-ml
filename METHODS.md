# Benchmark design

[Overview](README.md) · [Feature construction](src/representations.py) · [Model evaluation](src/evaluate.py)

## What enters a fold

The three studies contribute 837 metagenomic runs. I excluded 47 adenoma runs from the binary task and averaged four pairs of runs with repeated sample names in DRA008156 after checking covariate agreement. I treat the resulting 786 rows as observations. Unique patient counts remain unverified.

| Held-out study | CRC | Control | Training rows from the other two studies |
|---|---:|---:|---:|
| PRJEB7774 | 46 | 62 | 678 |
| PRJEB10878 | 74 | 53 | 659 |
| DRA008156 | 240 | 311 | 235 |

Each fold holds out a complete study. Disease labels come from study metadata. A model can exploit differences between its two training cohorts, and a new cohort can differ in recruitment, processing or population. The targeted question is how well the score ranks cases relative to controls **inside the held-out study**.

I used all three assay schemas to identify comparable columns. This retrospective choice requires knowing which features the test study measures. Availability in the schema allows zero abundance in any individual sample. The measurements and outcome labels from test rows do not enter the fitted scaling, variable-column filter or control strata. Each input representation uses the same 12,837 mapped features in the intersection. Conclusions apply to that subset.

## How the structural features are built

The starting values are relative abundances of metagenomic gene families indexed by [UniRef100](https://www.uniprot.org/uniref). One identifier can represent multiple records. In this project, each feature also belongs to a peptidoglycan hydrolase family.

1. Group the reference proteins by amino acid sequence with [MMseqs2](https://pubmed.ncbi.nlm.nih.gov/29035372/).
2. Compare predicted three-dimensional structures of sequence representatives using [Foldseek](https://www.nature.com/articles/s41587-023-01773-0). Map each representative back to all of its sequence group members.
3. Within each sample and enzyme family, sum the abundances of members sharing the same cluster. Build the sequence-only and structural representations separately. A final baseline pools all members of each enzyme family.

The benchmark begins with the saved memberships from steps 1 and 2. The exact upstream thresholds and versions remain unverified. It does not regenerate structures or infer catalytic function. The aggregation code checks that every sequence group has exactly one structural parent within its enzyme family, that two-stage and direct aggregation agree, and that every sample retains its total mapped abundance.

| Enzyme family | UniRef100 | MMseqs2 | Foldseek |
|---|---:|---:|---:|
| DL-endopeptidase | 315 | 110 | 39 |
| LD-carboxypeptidase | 2,876 | 103 | 32 |
| DD-carboxypeptidase | 9,646 | 628 | 169 |

### What the taxonomy check can establish

Reference annotations with known genera cover 276 of the 315 DL-endopeptidase features. Count each distinct genus once per group at each resolution. Then ask whether the parent of each annotated MMseqs2 group contains additional genera. A parent contains all its children, so breadth can only increase or stay flat. This is a descriptive coverage check. Enlarging groups alone can increase breadth.

Of the 38 structural groups with annotations, 33 span multiple genera and 26 span multiple phyla. A taxon can still dominate the observed abundance of a group. Distinguishing a change in taxon abundance from a change within a taxon requires sample-specific contributions. A follow-up would compare taxon-only models with taxon-plus-structure models under the same study splits, using taxonomically stratified abundances such as those described by [Franzosa et al.](https://pubmed.ncbi.nlm.nih.gov/30377376/). Even an incremental prediction gain would leave the mechanism open.

## Modelling choices

- **Random forest.** Use 300 trees, square-root feature sampling, seed 42 and the original relative abundance scale. This retains the settings of the earlier cross-cohort analysis. The number of candidate features per split therefore varies with dimension.
- **L2 logistic regression.** Transform fractions with log(1 + 10⁶ × abundance), then standardize each feature on the training observations. Use C = 1 and the liblinear solver. This tests whether conclusions persist under a linear decision boundary and a different preprocessing pipeline.
- **Fixed settings.** Drop columns constant in training. Use no outcome-based selection or tuning. This compares two fixed pipelines. It cannot isolate the effect of classifier choice from preprocessing.
- **Metrics.** CRC is positive. Calculate ROC AUC and average precision on each held-out study. Report the arithmetic mean of the three AUCs to give each study equal weight. Average precision depends on case prevalence, so inspect it separately per cohort.
- **Uncertainty.** In each fold, draw 2,000 stratified bootstrap samples of the held-out cases and controls. Use identical resampled indices across representations. The 2.5th and 97.5th percentiles give intervals for AUC and the paired difference, Foldseek minus comparator. These intervals condition on the fitted models. They exclude training variability and variation across new studies. An interval spanning zero does not establish equivalence.

## Three controls for the grouping rule

For each control, refit the same forest on 50 shuffled assignments per held-out cohort. Assignments are consistent across training and test rows in a fold. Labels, sample composition and total abundance are fixed. The controls change how the measured features are pooled.

| What moves | What stays fixed |
|---|---|
| Individual UniRef100 features | Enzyme family and number of UniRef100 members per structural group |
| Entire MMseqs2 groups | Enzyme family and number of sequence groups per structural group |
| Matched MMseqs2 groups | The above plus the counts of sequence groups in each abundance and prevalence stratum per structural group |

For the last control, calculate each sequence group's mean abundance and nonzero prevalence on training rows. Within each family, use percentile ranks on each quantity to form up to 16 joint bins. Permute structural labels within these bins. The resulting groups can differ in total abundance, number of raw members, covariance and taxonomy. The first two controls reuse a mapping across study splits. Matched controls depend on the training studies. Counts across permutations describe sensitivity to grouping. They are not independent clinical replications.

## Running on another dataset

Use Python 3.12 and the pinned packages in [requirements.txt](requirements.txt). Put the following comma-separated tables in an external directory. Each observation should be independent within study. Resolve repeat specimens before running.

| File | Required columns |
|---|---|
| abundance.csv | One unique sample key named `sample`, then one nonnegative relative-abundance column per feature |
| samples.csv | `sample`, `study`, `case` with 1 for CRC and 0 for control |
| mapping.csv | `feature` matching the abundance column names, `family`, `sequence`, `structure` |
| lineages.csv (optional) | `feature`, `genus`, `phylum`. Multiple reference lineages per feature are allowed. |

Use globally unique sample keys, a single common assay schema and complete assignments. For reproducible seeded fits keep row and column order fixed. Use a fresh output directory to keep datasets separate.

```bash
python3 src/evaluate.py /path/to/tables /path/to/results --trials 50
python3 src/figures.py /path/to/results /path/to/plots
```

The repository contains aggregate tables for the figures. Individual measurements, participant records, reference maps and upstream structure files remain private. The code exports no sample-level predictions or fitted models.
