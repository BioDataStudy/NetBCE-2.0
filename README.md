# NetBCE 2.0

**B-cell epitope prediction from protein sequences and structures with deep learning**

[Web server](https://bioinforlab.com/NetBCE/) · [Try a demo](https://bioinforlab.com/NetBCE/#results) · [Download models](#download-models) · [User guide](https://bioinforlab.com/NetBCE/#help)

## Overview

NetBCE 2.0 helps researchers identify candidate linear B-cell epitopes and review the experimental evidence for them. It ranks peptide regions from a protein sequence or a three-dimensional structure. The web server shows where the candidates lie, displays the scores along the sequence and links matching peptides to published assays when available. Its evidence library contains over 1.5 million B-cell assay records.

This repository includes the NetBCE inference scripts, configuration files and trained weights for both models. The web server provides the interactive viewer, structure preparation, experimental evidence lookup and downloadable reports. The original [NetBCE repository](https://github.com/BioDataStudy/NetBCE) remains available for the 2022 publication.

## Download models

| Inference package | Included NetBCE weights | Required backbone | Documentation |
| --- | --- | --- | --- |
| [Sequence ZIP · 6.80 MB](downloads/NetBCE_sequence_model.zip?raw=true) | Three checkpoints | [ESM-2, 650M](https://huggingface.co/biohub/esm2_t33_650M_UR50D) | [Sequence guide](sequence/README.md) |
| [Structure ZIP · 9.17 MB](downloads/NetBCE_structure_weights.zip?raw=true) | Three prediction heads | [SaProt, 650M AF2](https://huggingface.co/westlake-repl/SaProt_650M_AF2) | [Structure guide](structure/README.md) |

Each ZIP contains the corresponding inference scripts, configuration, NetBCE weights, instructions and file checksums. Extract the package and read its README. Obtain the pretrained backbone and software dependencies separately. If you download the entire repository, both ZIP files are in [downloads/](downloads/).

The structure package expects prepared inputs. For direct PDB or mmCIF upload, use the [web server](https://bioinforlab.com/NetBCE/#prediction).

## Web server

Open [Results](https://bioinforlab.com/NetBCE/#results) to explore a recorded example without submitting a job. For your own data, open [Prediction](https://bioinforlab.com/NetBCE/#prediction) and select a mode.

| Mode | Web input | Recorded examples |
| --- | --- | --- |
| Sequence | Pasted sequence, FASTA or TXT | [Single sequence](https://bioinforlab.com/NetBCE/#job/sequence-example) · [Batch](https://bioinforlab.com/NetBCE/#job/batch-example) |
| Structure-assisted | PDB or mmCIF | [Single chain](https://bioinforlab.com/NetBCE/#job/single-chain-example) · [Multiple chains](https://bioinforlab.com/NetBCE/#job/multi-chain-example) |

[![NetBCE 2.0 home page with two recorded examples and the model overview](docs/overview.png)](https://bioinforlab.com/NetBCE/)

## Model architecture

The sequence model uses ESM-2 to represent a peptide in its surrounding sequence. The structure-assisted model uses Foldseek and SaProt to represent the local structural environment. Each model has its own scoring scale. Scores indicate relative rankings and do not estimate binding probabilities.

![Sequence and structure-assisted models, with separate scoring paths](docs/architecture.png)

## Exploring web results

### Sequence prediction

In the web interface, the heatmap and score profile show the highest or mean score at each position. Selecting a candidate highlights its interval. The evidence panel distinguishes matches to predicted candidates from experimental peptides found anywhere in the input.

![Sequence view with candidate positions, score profile and experimental evidence](docs/sequence.png)

### Structure-assisted prediction

Select a chain to view its candidates on the structure and the score profile. Switch chains to inspect the other results.

![Structure view showing a selected region, its score profile and the evidence panel](docs/structure.png)

## Examples

The [example files](examples/README.md) pair web inputs with saved exports. The CSV files show the web interface's current-view format. The standalone packages have their own input and output conventions.

## Data and code availability

This release includes inference code and trained NetBCE weights. The training and independent test datasets are planned for public release upon acceptance of the accompanying manuscript. Training and data preparation scripts are outside this release. The [examples](examples/README.md) contain demonstration files and saved web exports.

The [SHA-256 manifest](SHA256SUMS.txt) covers the repository files, including both ZIP archives. Each archive also contains checksums for its extracted files.

## Citation

The original NetBCE method is described in the following paper.

Xu H, Zhao Z. [NetBCE: An Interpretable Deep Neural Network for Accurate Prediction of Linear B-cell Epitopes](https://doi.org/10.1016/j.gpb.2022.11.009). *Genomics, Proteomics & Bioinformatics*. 2022, 20(5), 1002–1012.

For the underlying models and tools, see [ESM-2](https://github.com/Biohub/esm-archive), [SaProt](https://github.com/westlake-repl/SaProt) and [Foldseek](https://github.com/steineggerlab/foldseek) for their publications and terms.

## License and contact

See [license scope](LICENSE), the [sequence package license](sequence/LICENSE.txt) and [third-party notices](THIRD_PARTY_NOTICES.md). The sequence package includes an MIT license. The structure package has no separate license file.

For questions, use the [NetBCE contact page](https://bioinforlab.com/NetBCE/#contact). Please keep private job IDs and result links out of public issues.
