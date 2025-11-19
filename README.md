# EqM Experiment Specification

This repository encodes the experiment plan described in the prompt. The
`eqm_project` package provides structured dataclasses and helper functions to
instantiate the training, inference-efficiency, and multi-modal composition
experiments for the EqM framework.

## Usage

```bash
python run_experiments.py
```

The script prints summaries for:

1. **Stage 1** training schedules (EqM-Base & EqM-Cond).
2. **Stage 2** inference optimization & condition-aware stopping (ACS) studies.
3. **Stage 3** multi-modal gradient combination experiments.
```
