# Independent large generalized eigensystem

The physical problem is the vibration spectrum of the Calgary Olympic Saddledome
arena. Use the complete 3,562 by 3,562 stiffness and positive diagonal mass
matrices of the BCSSTRUC3 collection, published by NIST from Boeing Computer
Services. The archived ELSES and structural trials used other inputs.
This pair represents a different model and observable from the
BCSSTK14 static solve. It shares the Harwell–Boeing collection with that solve.
The selection criteria are an identified engineering structure, a real symmetric
pencil with positive definite mass, a dimension comparable with PPE3594, and
public numerical entries. No subset of modes, coordinate permutation, loading,
regularization, rescaling or performance screen defines the trial.

Read the two Matrix Market files as binary64, expanding the symmetric storage.
Verify compressed SHA-256 before parsing. Preserve the input units. Report
eigenvalues of Kx = λMx without interpreting λ as a frequency in Hz.
[Stiffness](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc3/bcsstk24.html)
and [mass](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/bcsstruc3/bcsstm24.html).

## Primary GPU comparison

Use the archived 2026-12-22 A100 implementation. All three internal policies
use the same fast.so compiled by stages/01-compLib.py with the interval filter,
merged wide rectangles, four packing channels and Barrett reduction. Use the
archived cuOzBLAS NearSum shared object and its 8 GiB workspace. Check the
program, selector, CUDA sources and binary digests in frozen.json. Lock the four
policies and their warm-up order to uniform (0), fixed32 (32), mixed (−2) and
NearSum (−10). The mixed selector evaluates uniform, 32-bit bins and 8-bit bins
with the archived cost rule separately for each product. No fitting or tuning.

Run one warm-up per method followed by seven paired rounds. Independently shuffle
the four methods in each round with NumPy default_rng seeded with 78014701.
Use four BLAS threads. Repeat the full generalized LAPACK gvd solve and
verification for every method and round. The elapsed application time includes
CSR-to-dense conversion, eigensolution, outward sparse products and residual,
both correctly rounded dense products, transfers, bounds and endpoints. Report
both product times, their sum, verifier time, solve and total wall time in ms.
Input download, parsing, post-run comparisons, output serialization and
independent audits lie outside that timer. Keep all rows, failures and overlaps.
Use a fresh output directory for each invocation.

For each product, compare all 12,687,844 binary64 outputs and both 3,562-entry
endpoint vectors bitwise to uniform warm-up. Save vectors, endpoints, hashes
and all witness positions. Run the archived independent dyadic audit and check
the gvx eigenvalues against the intervals in sorted order. Report strict gap
count and interval radii, including overlap. Only claim separation where proved.
For each baseline (uniform, fixed32, NearSum), report within-round ratios
baseline / mixed, differences baseline − mixed and mixed win counts for total
and combined product times. Exclude warm-up. Aggregate with medians, using all
seven complete pairs. Do not select a best control after examining outcomes.

## Independent CPU check

Use one BLAS thread and LAPACK gv to obtain all modes within the host memory
budget. The CPU check uses a different eigensolver driver and supplies separate
evidence on the input and numerical method. The GPU trial must generate its own
gvd operands, plans and timings.

Evaluate the archived sparse and residual enclosures in column blocks. For
each computed pair (λ,x), bound the distance to the nearest exact eigenvalue by
‖M⁻¹ᐟ²(Kx−λMx)‖₂ / ‖M¹ᐟ²x‖₂ using outward arithmetic. This follows by expanding
M¹ᐟ²x in an orthonormal eigenbasis of M⁻¹ᐟ²KM⁻¹ᐟ². Each interval establishes
existence. Greedily count pairwise disjoint intervals by earliest upper endpoint
to lower-bound the number of distinct eigenvalues covered. Keep every interval.

For every column of X, lower MX, and lower KX−MXΛ, record the exact dyadic width.
Use the archived plan calculator at bin widths 0, 8 and 32 and replay the frozen
mixed cost on those widths. These are logical plans for CPU operands. At the
archived 10 × 10 grid plus 128 draws (seed 381868, duplicates removed), check
the sparse and residual enclosures by integer arithmetic and save correctly
rounded exact-dyadic dense dot references. No GPU comparison is inferred from
these references.
