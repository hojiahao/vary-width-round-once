# Prospective second DF-MP2 input

Select neutral, closed-shell methane with carbon at the origin and hydrogen
atoms at (a,a,a), (a,-a,-a), (-a,a,-a), and (-a,-a,a), in that order,
where a is the decimal binary64 input 0.629118 Å. This prescribed idealized
tetrahedron has a C–H distance of approximately 1.09 Å. Use every atom,
the spherical cc-pVDZ basis, RHF threshold 1e-10, native PySCF DFRMP2
with its default auxiliary basis, and all occupied orbitals. Evaluate the
complete geometry-to-energy computation. Retain every intercepted product
from the native energy routine (15 with five doubly occupied orbitals).
This is a prospective additional input in the existing molecular energy
application, selected after the first two blind application families. It
must be reported even if it shows no speedup.

Use the frozen A100 binary and time model already used on water. Run one
warm block followed by seven rounds, with uniform, group8, group32,
old automatic and new automatic in random within-round order from seed
20261204 and one BLAS/OpenMP thread. Collect all per-call times and choices,
MP2 and full application wall times, output words and total energies.
Require exact agreement of all five policies including every energy bit.
Independently check every contraction from stored original operands using
arbitrary-precision dyadic arithmetic. Run the unmodified PySCF CPU path
at the same geometry outside timings for an additional energy comparison;
report differences in hartree. Preserve input geometry, raw timing records,
actual orbital energies, first-run contractions and the source hashes.
