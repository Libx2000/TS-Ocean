# Training and evaluation workflow

The scientific hyperparameters are in `configs/paper.json`. Path relocation is
handled by `scripts/configure.py`, which recalculates configuration pins for a
new run. Original run fingerprints are provenance, not replacement receipts for
a newly trained model. Use the compact results route to inspect the archived
paper values without retraining.

## 1. Prepare input products

Obtain the GLORYS, CRA5/ERA5 and EN4 products and the CRA5 decoder/checkpoint
from their providers. Copy `configs/preprocessing.example.json` to
`configs/preprocessing.local.json` and fill the six source/output paths.
The external decoder is not redistributed. The prepared ocean domain is
135-205 E, 15 S-15 N. The experiment then selects the upper 500 m plus the next
depth node. See DATA_FORMAT.md.

```bash
# One allocation, CPU parallelism plus resident CRA5 GPU decoding.
TS_CPUS=16 TS_WORKERS=8 bash slurm/submit.sh preprocess
```

The 24-hour budget is a checkpointing limit, not a completion guarantee.
Exit code 75 means the same stage can be resubmitted after the previous job
ends. Inspect prepared-product completeness before caching. ERA5 precipitation
and full surface-flux availability are not prerequisites for the paper's
12 atmospheric-history channels; wind-stress inputs are proxies.

## 2. Configure paths and cache

Run the configuration command in README.md. The resulting `*.local.json`
files are machine-specific and excluded by .gitignore.

```bash
bash slurm/submit.sh cache
```

The paper's new normalization is subsequently recomputed using 1993-2012 by
the v3 learning stage. Earlier cache statistics are not reused for that fit.

## 3. Auxiliary numerical experiment

The supplementary 2018 convergence sample was generated from the earlier
forecast recipe (1993-2017 fitting; 2018 selection). If these 2018 fields are
already available with valid receipts, configure `--legacy-run` accordingly.
For a fresh reconstruction:

```bash
bash slurm/submit.sh legacy-audit
# Inspect the audit, then explicitly accept the recorded setup:
python scripts/run.py legacy-approve --acknowledge-audit
bash slurm/submit.sh legacy-train
bash slurm/submit.sh legacy-predict
```

Wait for each job to finish before submitting the next. Then:

```bash
bash slurm/submit.sh pilot
bash slurm/submit.sh numeric
# Inspect residuals, iteration counts and increment matching:
python scripts/run.py approve-numerics --acknowledge
```

`pilot` is a small input check. The formal numerical sample has eight 2018
initializations, three leads and instability-stratified columns. It is not an
area-representative skill estimate. Full-domain profile controls are evaluated
again alongside the new forecasts.

## 4. Main learning experiment

```bash
bash slurm/submit.sh smoke
bash slurm/submit.sh learn
```

Within one allocation, `learn` runs the EN4 source/support audit, early-period
normalization, new forecast fit, out-of-sample upstream predictions, correction
sample construction, all six corrector fits and 2018 validation. Completed
stages and budget checkpoints are reused only after their bindings match.
The two corrector variants share capacity, features, sampling, increment bounds,
seed list and selection criterion; structural terms are added together.

## 5. Freeze and evaluate

Inspect all validation seeds and supports before freezing:

```bash
python scripts/run.py freeze --acknowledge
bash slurm/submit.sh test
bash slurm/submit.sh later
bash slurm/submit.sh report
```

Submit these jobs one at a time and wait for completion. The 2019-2023 periods
are retrospective evaluations, not newly unseen data. The later period is a
temporal extension within the same archive. The code does not establish EN4
independence from GLORYS. Both numerical residuals and physical/state scores
must be retained when interpreting the experiment.

The compact result deposit already contains all three evaluation summaries,
the six-seed scores, numerical traces, figure inputs and resampling inputs.
The primary statistical intervals are conditional on the fitted checkpoints.
Retraining on different hardware/software may produce different checkpoints;
the supplied results route reproduces the archived analysis directly.
