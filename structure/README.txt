NetBCE structure prediction model
Release netbce-2222-training-refs-20261216.2
Website model NetBCE2/frozen-SaProt650M/original-three-heads/v1

The structure/structure_model/ folder contains the three trained heads, a
portable model_config.json, predict_regions.py and the website policy.
Use SHA256SUMS.txt to check the extracted files. The original config digest
is recorded separately because this copy removes machine-specific paths.
The parameter files are unchanged. Supply the external SaProt backbone
listed in model_config.json and local NumPy, PyTorch and Transformers.
The web application, structure preparation, evidence and exports are separate.

The model accepts lengths 5 through 23. Website reports use 12, 15 and 16.
The structure policy is independent of the sequence training reference table.
The provisional Mid cutoff is 0.8989915450414022. High begins at 0.9336560964584351.
Both lower bounds are inclusive. Scores below Mid do not qualify.
The postprocessor compares unrounded scores. Scores are not calibrated probabilities.
Each chain is processed separately. The highest score ranks first, followed by
longer length, lower start and lower end. Overlapping intervals are grouped
under the first retained interval they touch. Group members remain in the output.

From the model folder, for a table of previously scored regions, run
python candidate_postprocess.py regions.tsv scores.tsv display.json
regions.tsv needs id, chain, start, end and optionally sequence. Inputs use
zero-based, end-exclusive coordinates. scores.tsv is the unrounded table from
predict_regions.py with the same unique IDs. Output coordinates start at one
and include the last position. Use one structure per run. The result includes
all website-length windows and grouped candidates per chain. The summaries
require the same eligible windows as the web report.
