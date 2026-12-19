NetBCE sequence prediction model

The archive contains three selected trained checkpoints, model configuration,
inference code and a candidate postprocessor. The pretrained ESM2_t33_650M_UR50D
backbone and Python dependencies are separate. environment.json records the
versions used on the tested server; install a CPU/GPU PyTorch build appropriate
for your computer. The supplied backbone files must match config.json hashes.

Example (run from the extracted directory):
python inference.py --backbone-dir /path/to/esm2 --model-dir . --input example.json --mode scan --window-length 15 --device cpu --threads 4 --output scan.json
python candidate_postprocess.py scan.json candidates.json

The scan accepts window lengths from 5 to 23 aa. The default is 15 aa.
The model uses 50 residues of context with terminal padding. The scan uses all
starts up to the per-input limit of 100 windows. Longer inputs use evenly
spaced starts including both endpoints. Uncovered positions are null.
When a single window covers the entire input, only a whole-input score is shown.

The postprocessor uses the length-specific P90 (Mid) and P95 (High) training
references in references.json. Scores are compared at full precision.
The default retains non-overlapping candidates in descending score order,
breaking ties by start and end. Use --keep-overlap only for a corresponding
overlap-enabled result. The original scores are retained in scan.json.
These bands describe relative scores. They do not estimate probabilities.

Release netbce-2222-training-refs-20261216.2
Website model NetBCE_CTX50_base_20261106
The 15 December 2026 training table is the sole Task 1 selection policy.
Each length has two inclusive cutoffs. Scores below Mid are ineligible.
Mid includes its lower bound and excludes High. High includes its lower bound.
A whole-input score is ungraded. The individual cutoffs express positions
in the training distribution. They are not calibrated probabilities.
Check SHA256SUMS.txt after extraction. The backbone is an external dependency.
The runtime versions in environment.json describe the recorded web environment.
