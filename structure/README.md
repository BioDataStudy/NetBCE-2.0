# Structure-assisted package

[NetBCE 2.0](../README.md) · [Download structure package](../downloads/NetBCE_structure_weights.zip?raw=true) · [Checksums](../SHA256SUMS.txt)

The ZIP includes three trained NetBCE prediction heads, inference scripts and configuration. The [SaProt backbone](https://huggingface.co/westlake-repl/SaProt_650M_AF2) is a separate dependency. The [instructions](README.txt) describe the extracted archive.

| File | Contents |
| --- | --- |
| [model_config.json](structure_model/model_config.json) | Model configuration |
| [website_policy.json](structure_model/website_policy.json) | Scoring and reporting policy |
| [README.txt](README.txt) | Archive layout and requirements |

The web server prepares uploaded structures and provides interactive views and exports. The standalone package expects prepared inputs. See the [recorded example](../examples/README.md) for a sample web export.

The original archive contains no separate license file. See the [license scope](../LICENSE).
