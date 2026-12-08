# Transfer test on a verified rectangular SVD

The inputs are the two 1,033 by 320 surveying least-squares matrices in the
Harwell–Boeing LSQ collection, WELL1033 and ILLC1033. This pair was selected
before observing timings or plans, to hold shape and sparsity pattern constant
while changing conditioning. Use every row, column and stored coefficient.
The scientific output is a certified enclosure of each of the 320 sorted
singular values of the represented binary64 matrix. This is one application
family with two inputs. The benchmark implements a posteriori verification
using LAPACK and a polar-factor perturbation bound. It does not benchmark
INTLAB, the LSQR solver, or a production surveying package.

- Source [NIST Matrix Market LSQ](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/lsq/lsq.html).
- Download /pub/MatrixMarket2/Harwell-Boeing/lsq/{well1033,illc1033}.mtx.gz from math.nist.gov.
- SHA-256 of well1033.mtx.gz is 5489ac8433eb94f98e9f452c0501eb62df545070749e45636cdaf701df5f3444.
- SHA-256 of illc1033.mtx.gz is 198613a53f044d83c996b5d81d12ad8aa7625e6e6e58d96c42d25a533bf48e61.

For each fresh application invocation compute a thin double-precision SVD
(gesdd), evaluate the two factor Gram matrices and the complete factor
reconstruction with the selected multiplication policy, then form outward
intervals. These are the three matrix products of the verifier. Audit dot
products and cross-check with a second LAPACK driver outside reported timings.
Report data conversion/densification, CPU decomposition, all three products
including host/device transfers, scalar enclosure work, and complete wall time
starting from the in-memory parsed input. Compilation, file input, output
serialization, and bitwise comparisons between runs are outside application
timings. Match CPU threads across policies. Warm each policy once. Seven
paired rounds with randomized within-round order (seed 30604), report every
round, both inputs, and signed differences relative to the fixed execution
policies. Include both automatic selectors frozen before any policy times
or choices are inspected. Test all products and all interval endpoints
bitwise against uniform. Failure to enclose or any mismatch invalidates
the affected run. Keep raw measurements, inputs, first-run factors, products,
endpoints and library/source checksums.

Background on verified singular-value computation: S. M. Rump, BIT 51
(2011), 367–384, https://doi.org/10.1007/s10543-010-0294-0 .
