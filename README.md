# Beyond the One True Algorithm

**A comparative survey of bipartite normalization methods and where to use them**, by Dalila Benachenhou (Melange Research, Inc.)

📄 **[Read the paper (PDF)](paper/Bipartite_Survey_IEEE.pdf)** · DOI: [10.5281/zenodo.25779839](https://doi.org/10.5281/zenodo.25779839)

Many datasets link two kinds of things: countries and products, plants and pollinators, users and films. Web search, economics, ecology, statistics, and recommendation each built their own algorithm for this kind of data, and people tend to know only the one from their own field. This survey puts them side by side: what each one computes, when it works, when it fails, and where to use it.

## Which method should I start with?

| If you need… | Start with | Check first |
|---|---|---|
| A baseline for any ranking | Degree (count the links) | Nothing |
| A table that matches known totals | IPFP | That a solution exists (maximum-flow test) |
| A soft matching or balanced assignment | Sinkhorn–Knopp | The regularization strength |
| Prestige by association | HITS | That the graph is connected |
| Relevance to a given user | BiRank or personalized PageRank | Whether they beat one normalized pass |
| The main contrast between rows | Economic Complexity Index (ECI) | The gap between the second and third eigenvalues |
| Capability, where weak partners are evidence | Fitness–Complexity (FC) | `support_test` in this repository |
| The same on sparse data | Regularized FC (FC-reg), or a power map | Sensitivity to the constant |
| Importance of groups and members together | Hypergraph centrality | The degrees of the couplings |
| Categories learned from a stream | Adaptive resonance theory (ART) | The vigilance setting |

The reasons, conditions, and references are in the paper. The code covers every method in this table except ART.

## Try it on your own data

You need a recent Python 3 (tested with Python 3.13).

```
pip install -r requirements.txt
cd code
python example.py                 # a small built-in example
python example.py my_table.csv    # your own table
```

In `my_table.csv`, the first column holds the row names, the first line holds the column names, and all entries are zero or positive. The script ranks rows and columns with five methods and tells you whether Fitness–Complexity can work on your table before you rely on it.

To call the methods from Python:

```python
import numpy as np
from bna import birank, fc_reg, support_test

A = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]])
row_scores, col_scores, info = birank(A)
status, rows = support_test(A)    # 'full', 'partial', or 'none'
```

`fc` returns the logarithms of its scores, because the scores themselves can become too small for a computer to store.

## Reproduce the paper

Run these from the `code` folder, in this order:

```
python get_data.py        # downloads the public datasets into code/data
python test_bna.py        # checks the methods against known answers
python experiments.py     # main experiments
python extra.py           # worked example, intervals, recommendation, table repair
python figures.py         # the two results figures
python check_results.py   # compares your numbers with the ones in results/
```

The whole run took about two minutes on our test machine, with Python 3.13; allow longer on a laptop. Random seeds are fixed, and each data source is fixed to one version. To use the exact package versions behind the paper, install `requirements-exact.txt` instead of `requirements.txt`.

## What is in each folder

- `paper/`: the PDF, its LaTeX source, and the figures
- `code/`: `bna.py` holds all the methods; the other scripts run the examples, tests, and experiments
- `results/`: the numbers behind the paper's tables and figures

## Version history

- **Version 2** (December 31, 2026): clearer descriptions of settings (BiRank prior, NEC-max exponent, stopping rules, bootstrap, ties, and which methods the stability test covers), a general proof of the BiRank limit, a larger Figure 2, and fixed versions for data and packages. No result or conclusion changed.
- **Version 1** (December 30, 2026): first public version.

## Data

The datasets are downloaded from their public sources and are not included here. If you use them, please cite the original authors:

- **Trade and GDP**, 1998–2000: from the R package `economiccomplexity`. M. Vargas, *J. Open Source Softw.* 5(46), 1866, 2020. [doi:10.21105/joss.01866](https://doi.org/10.21105/joss.01866)
- **Pollination**: M. Kato, T. Makutani, T. Inoue, and T. Itino, *Contrib. Biol. Lab. Kyoto Univ.* 27, 309–375, 1990, from the R package `bipartite`.
- **Movies**: a MovieLens sample from the R package `dslabs`. F. M. Harper and J. A. Konstan, *ACM Trans. Interact. Intell. Syst.* 5(4), 2015. [doi:10.1145/2827872](https://doi.org/10.1145/2827872)

## Use of AI

The survey grew out of an earlier manuscript written by the author. An AI system, Claude (Anthropic), helped develop it into its present form, wrote the code, and ran the experiments. Gemini, Mistral, and Perplexity were used to critique drafts. The author directed the work and takes full responsibility for the content. Details are in the paper's acknowledgment.

## License

Code: [MIT](LICENSE). Paper, including its figures: [CC BY 4.0](paper/LICENSE.md). You may use and adapt both, as long as you keep the credit.

## Questions and corrections

Please open an issue. Corrections, missing references, and uses in other fields are welcome.
