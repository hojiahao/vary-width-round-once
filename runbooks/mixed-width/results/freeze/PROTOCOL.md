# Frozen selector for the A100 mixed-plan experiment

The CUDA planner and its two benchmark entry points were frozen on 2026-12-07 at 04:53:45 UTC, before running the selector on the held-out application. `SOURCE.sha256` pins the copies in this directory. The manifest SHA-256 is `3d99ceadf518af688caa3d5d5bd6a28e2e6e53b9d1cec4b76040dac736c65117`.

The development input is the previously measured PPE3594 eigensystem, with orthogonality and residual products. `PPE3594-development-scores.csv` records the two products' proxy scores computed from archived H100 `PPE3594-plans.csv`. GPU timings of the new selector are collected in the parent experiment directory. The calculation on archived plans predicts 32-bit grouping for both PPE3594 products.

## Decision rule

The candidates are uniform, 32-bit row and column bins, and 8-bit bins. For fewer than 64 million scalar product terms the selector chooses uniform. Larger products use these scores.

1. For a CRT rectangle the work is its row count rounded up to 16, times its column count rounded up to 16, times its inner dimension rounded up to 32, times its certified modulus count.
2. For a rectangle requiring a wide accumulator the work is its actual output count times the actual inner dimension times 108. This weight is a design estimate of twice the 54-modulus basis capacity. It is a cost-model coefficient. It does not enter the rounding proof.
3. The score is the sum of these terms plus 350 million per extra rectangle. The launch penalty, 64-million-term cutoff and 6% margin come from the legacy policy. A grouped plan must cost strictly less than 94% of the uniform proxy. Take the lowest qualifying cost, breaking equal grouped scores in favor of 32-bit bins.

The only run-time inputs to the decision are matrix dimensions and scanned widths. The score evaluates whole rectangles. Each selected CRT rectangle still has to pass the existing strict bound and the local INT32 accumulator capacity check. The wide path computes the exact integer accumulation for its rectangle. Scanning, candidate planning, packing, cuBLAS calls, wide arithmetic, reconstruction and scatter all remain inside the measured product call. The application also includes data transfers and the surrounding scientific computation. Strong output checks and checksums are collected separately from timing as specified by the harness.

## Interpretation

The three fixed controls use the same code and inputs. Report all three alongside the frozen selector. Compare paired end-to-end and product times against uniform and the fastest fixed control. PPE3594 is development evidence and PPE354 is a same-family control. Only observations on an independently selected scientific application count as external tests. Comparing the selected physical bin width and each fixed control identifies whether a win stems from grouping or from an improved plan decision. The cost estimate includes the rectangle launch term and arithmetic work but leaves packing, CRT recovery and hardware effects to be judged by actual timings.
