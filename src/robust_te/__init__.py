"""robust_te: code for the FYP on adversarially robust DRL traffic engineering.

Sub-modules are added phase by phase:
  data      - loading and cleaning topology and traffic matrices   (Phase 1)
  routing   - candidate paths, link loads, MLU                      (Phase 1)
  lp        - LP optimum and LP-on-previous-matrix baselines        (Phase 2-3)
  env       - one-step Gymnasium environment for PPO                (Phase 4)
  perturb   - Gamma-set, worst-case greedy, random control          (Phase 5)
  evaluate  - shift suite, metrics, statistics                      (Phase 6-8)
"""

__version__ = "0.1.0"
