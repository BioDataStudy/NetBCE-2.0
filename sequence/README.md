# Sequence package

[NetBCE 2.0](../README.md) · [Download sequence package](../downloads/NetBCE_sequence_model.zip?raw=true) · [Checksums](../SHA256SUMS.txt)

The ZIP includes three NetBCE checkpoints, inference scripts and configuration. The archive retains the original directory name `training/` for the checkpoints. It contains no training records or training scripts.

The [ESM-2 backbone](https://huggingface.co/biohub/esm2_t33_650M_UR50D) and Python dependencies are separate. The [instructions](README.txt) refer to the extracted ZIP. See [environment.json](environment.json) for the recorded versions and [config.json](config.json) for expected file hashes.

| File | Contents |
| --- | --- |
| [README.txt](README.txt) | Setup and usage for the complete archive |
| [environment.json](environment.json) | Recorded software versions |
| [config.json](config.json) | Model configuration |
| [references.json](references.json) | Package references |
| [example.json](example.json) | Example supplied in the archive |
| [LICENSE.txt](LICENSE.txt) | Original MIT license and copyright notice |

The [web examples](../examples/README.md) illustrate exported results. The command-line example uses the archive's own format.
