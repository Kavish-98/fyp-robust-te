# Adversarially Robust DRL for Network Traffic Engineering

Final-year project, Kavish Vimansha Weerasingha. Supervisor: Sasith Himsara Senanayake.

A PPO traffic-engineering agent picks split ratios over k candidate paths for every
source-destination pair, with the goal of keeping maximum link utilisation (MLU) low.
The project compares three ways of training the same agent:

1. **Vanilla**: real historical traffic only
2. **Random control**: up to Γ demands raised at random within the budget
3. **Worst-case**: up to Γ demands raised by the exact greedy worst case for the current routing

Performance is reported as normalised MLU (agent MLU / LP-optimal MLU) under a suite of traffic shifts.

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python scripts/check_env.py
pytest
```

## Layout

```
configs/           experiment settings (one file per run type, added later)
data/raw/          downloaded datasets (not in git)
data/processed/    cleaned arrays produced by scripts (not in git)
notebooks/         exploration only; final code lives in src/
results/           run outputs, logs, figures (not in git)
scripts/           entry points you run from the command line
src/robust_te/     the project code, one sub-module per pipeline stage
tests/             pytest checks for each stage
```

## Progress

- [x] Phase 0: environment, repo, layout
- [ ] Phase 1: Abilene data, candidate paths, link loads, MLU
- [ ] Phase 2: LP optimum and timing test
- [ ] Phase 3: splits and non-learned baselines
- [ ] Phase 4: Gymnasium environment and vanilla PPO
- [ ] Phase 5: Γ-set, worst-case greedy, random control
