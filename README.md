# Does protein structure improve cross-cohort prediction of colorectal cancer?

When a microbial gene is less abundant in colorectal cancer (CRC) samples, what changed? The species carrying it may have become less common. Another species may carry a different sequence that performs a similar biochemical role. A gene-by-gene comparison can miss that replacement.

I used Foldseek to group microbial enzymes by their predicted 3D structures across lineages, then tested how much information those groups retained when a classifier encountered a new study.

**Foldseek reduced 12,837 metagenomic features to 240 structural groups.** In the annotated subset, structural groups spanned more genera than sequence groups. Sequence clustering alone was competitive across all three studies.

## From sequences to candidate functions

I focused on three families of peptidoglycan hydrolases in gut metagenomes. For every sample I represented the same measured abundance four ways.

| Representation | How the features are defined | Features |
|---|---|---:|
| UniRef100 | Abundance assigned to each reference sequence group | 12,837 |
| MMseqs2 | Pool related amino acid sequences within each enzyme family | 841 |
| Foldseek | Group sequence representatives by similarity of their predicted 3D structures | 240 |
| Family totals | Sum all mapped measurements within each enzyme family | 3 |

Two proteins can have similar folds even when their sequences have diverged. The [Foldseek](https://www.nature.com/articles/s41587-023-01773-0) step lets proteins from different lineages contribute to the same feature. I checked this directly using the subset of DL-endopeptidases with reference annotations. Of 32 sequence groups linked to a single genus, **27 joined structural groups spanning multiple genera**. Across all 97 annotated sequence groups, [78 gained genera](results/gain.csv).

This is a way to propose functional groups. A shared fold alone cannot establish equivalent activity. The measurements capture relative gene abundance in metagenomic DNA. They cannot tell us how strongly a gene was expressed or how much of a sample’s signal came from each species.

## Can the classifier transfer to another study?

I trained on two studies and tested on the third, rotating through all three. Each comparison uses the same 360 CRC and 426 control observations. This split tests whether the model can rank CRC cases above controls in a study it has never trained on. A random forest tests nonlinear splits and interactions. L2-regularized logistic regression checks how much of the result persists with a linear decision boundary.

| Representation | Mean ROC AUC · random forest | Mean ROC AUC · logistic regression |
|---|---:|---:|
| UniRef100 | 0.645 | 0.612 |
| MMseqs2 | 0.669 | 0.645 |
| Foldseek | 0.638 | 0.645 |
| Family totals | 0.455 | 0.447 |

Each study gets equal weight. The averages hide a reversal. With logistic regression, structural grouping gained 0.082 AUC over sequence clustering in PRJEB7774 and lost 0.072 in PRJEB10878. All six paired intervals for the difference between Foldseek and MMseqs2 include zero.

![ROC AUC by held-out cohort and model, with 95% bootstrap intervals for each representation](figures/held-out.png)

*Each row holds out an entire study. The dashed line marks chance ranking. [See the paired differences, uncertainty intervals and average precision](results/metrics.csv).*

## What did the first shuffle actually test?

My first control randomly reassigned individual UniRef100 features within each family while keeping group sizes fixed. Foldseek beat every shuffle in every cohort. But shuffling individual features also broke up the sequence groups that Foldseek starts from.

I repeated the experiment while keeping those sequence groups intact. Then I restricted the shuffles further, matching groups by prevalence and mean abundance in the training data.

![Three grouping controls in each held-out study. Foldseek beats all individual-feature shuffles and overlaps both sequence-preserving controls.](figures/controls.png)

*Each dot is a forest trained with a shuffled mapping. The vertical line gives the original Foldseek result. Counts show how often a shuffled mapping reached or exceeded it.*

| Grouping rule | Mean held-out forest AUC |
|---|---:|
| Shuffle individual features | 0.560 |
| Shuffle intact sequence groups | 0.652 |
| Shuffle intact groups within prevalence and abundance strata | 0.636 |
| Use the original structural mapping | 0.638 |

**The choice of control changes the conclusion.** Preserving sequence groups accounts for much of the apparent advantage over the initial shuffle. Foldseek compresses the sequence representation by a further 71.5%, but this benchmark gives little evidence of a structure-specific prediction gain.

The biological question remains open. To test whether structure captures information beyond the organisms carrying these genes, I would compare taxon-only models with models that also include structural groups, using species-resolved measurements and the same held-out studies.

## Reproduce the analysis

The included aggregate results support figure regeneration. Individual study records and protein mappings are excluded. The benchmark accepts new abundance tables and precomputed memberships.

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 src/figures.py
```

[Study design, assumptions and input format](METHODS.md) · [Feature construction](src/representations.py) · [Evaluation and controls](src/evaluate.py) · [Aggregate results](results/)
