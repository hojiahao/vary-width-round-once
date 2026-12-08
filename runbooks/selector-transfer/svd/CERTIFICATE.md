# Thin-SVD enclosure

Write the computed factors as U, S and V, where S is diagonal with descending
nonnegative entries and U has orthonormal columns in the exact limiting case.
All bounds refer to the actual binary64 input A. Each reported dot product z
was rounded once to nearest binary64 by the multiplication backend. The
distance from z to either adjacent floating-point number provides an outward
bound for its rounding error. The same observation controls the individual
rounded products in T = RN(U S). Thus the three multiplications and elementwise
bounds yield

    eU >= ||UᵀU-I||F,     eV >= ||VᵀV-I||F,
    eR >= ||A-T Vᵀ||F,     eS >= ||T-U S||F.

For eU,eV < 1, the thin polar factors P,Q of U,V have orthonormal columns.
For any singular value x of U, |x−1| = |x²−1|/(1+x) ≤ eU. Consequently
||U-P||₂ ≤ eU, and likewise ||V-Q||₂ ≤ eV and ||V||₂ ≤ sqrt(1+eV).
Decomposing A-P S Qᵀ as (A-T Vᵀ) + (T-U S)Vᵀ + (U-P)S Vᵀ + P S(V-Q)ᵀ
gives the following spectral-norm bound.

    r = eR + eS sqrt(1+eV) + s₁ (eU sqrt(1+eV) + eV).

The singular values of P S Qᵀ are the entries of S. Weyl's singular-value
perturbation inequality gives |σᵢ(A)-sᵢ| ≤ r for each ordered index,
including clusters. The C++ verifier uses binary64 arithmetic rounded upward
for nonnegative sums, products, square roots and upper endpoints. It rounds
the lower endpoint down by negating an upward-rounded difference. On these
inputs r is finite. Failure of the rank or finiteness check aborts the run.
