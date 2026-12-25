# Shape, operand identity and local width on A100

The development data are eft48, eftlayout, eft60, eft51 and the seven public
products in eft7. At K=240 the 100-square and 2000-square products gave
opposite choices. We therefore fix both K and area limits before the trial.

Round M and N up independently to multiples of 16. Use the general tiled
interval filter if at least one row of this table admits the product.

| Maximum K | Maximum padded output area |
|---:|---:|
| 96 | 4,194,304 |
| 224 | 393,216 |
| 256 | 65,536 |

For eligible squares only, compare the device operands A and B-transpose
bit for bit, including signed zero. A match uses the lower triangle, exact
repairs and a mirror. A mismatch takes the general filter. Ineligible
products route to the original layout selector, which uses the histogram
selector above K=256. The public trial function is hybrid_run, with arm 6
selecting the full policy. The CUDA kernel has no access to the case name,
distribution, witness answers or offline operand check.

## Evaluation

Generate and verify the fixed SHA-256 manifest before executing timings.
The 56 products comprise 20 pairs of squares and 8 orientation pairs of
rectangles. For squares, rotate the rows of B-transpose by one for the
non-Gram control. For rectangles, exchange the two operands for the
opposite orientation. Each pair shares the same base arrays. Each shape
has two row-gain probabilities (1/8, 1/2) and two numeric regimes
(15-bit signed-magnitude inputs and 48-bit dyadic sensor values scaled
by 2^-48). High-gain rows shift a random half of their entries by 32 bits.
The regimes differ in precision as well as exponent, so a difference
between them cannot be attributed solely to being integer-valued.

Each case uses the same resident buffers, 11 shuffled blocks of seven
policies, one immediate warmup per policy per block, and one timed call.
Time includes dispatch, every required device scan, transfer of the identity
flag, planning, repairs, mirror and synchronization. Upload, workspace
growth during warmup, output poisoning, verification and diagnostics are
outside the timing. Record the sum of per-input medians, count of paired
wins, and stratified results. The primary contrast is hybrid vs layout,
with shape vs layout measuring the area rule alone and hybrid vs shape
measuring the identity check plus triangular computation. Keep all rows
including regressions. The public products can be replayed as development
checks and must be summarized separately. The 56 products share inputs
within pairs and do not represent 56 independent workloads.

Every call is checked against a uniform whole-output reference and 512
Python integer-dot witnesses per case, each rounded once and scaled
exactly within the normal range. Additional controls exercise cancellation,
signed-zero identity, partial tiles and exact repairs. They are excluded
from performance summaries.

From the code root, run the first command. Run subsequent commands from
the staged directory on a CUDA A100 host.

    python3 -IB runbooks/matched/hybrid_trial/prepare.py /tmp/hybrid
    bash build.sh
    bash run.sh blind
    python3 -IB score.py blind/trial --manifest manifest.csv

The frozen manifest digest is
360bb51504d4270a3dc92ea367293aeb5c11e06f10f0e68f35a549fefa1067b2.

## Block-aggregated identity and external comparisons

Treat the 56 inputs as development data for the second gate. Its original
and pooled variants share one DSO and the same eight-arm randomized blocks.
The second arm changes a global atomic write on every differing lane to at
most one atomic per differing thread block. The separate confirmation set
contains 16 pairs over the four new square sizes 336, 672, 1296 and 1968
with K of 29, 57, 79 and 94 respectively. Its manifest digest is
1e2e8824feb32f2bf56c44ac4f39cb041932bc98de2f203c42f1113452dcc923.

For these commands use an experiment directory containing the original
staged files in combo/, the two sibling runbook directories hybrid_gate/
and hybrid_peers/, and the frozen, built peerpack/ and vendorpack/ trees.
Rename the v1 library after its standalone trial because a file named
hybrid.so masks hybrid.py when imported from another driver.

    mv combo/hybrid.so combo/hybrid-v1.so
    python3 -IB hybrid_gate/prepare.py combo gate2
    (cd gate2 && bash build.sh)
    python3 -IB hybrid_gate/new_inputs.py gate2/new32
    cmp hybrid_gate/manifest.csv gate2/new32/manifest.csv
    python3 -IBu hybrid_gate/run.py --inputs combo/blind/inputs --manifest combo/manifest.csv --output block56
    python3 -IBu hybrid_gate/run.py --inputs gate2/new32 --manifest hybrid_gate/manifest.csv --output block32

Use gate-summary.json for the gate comparison. The seven-arm driver's
summary.json always counts wins relative to the original hybrid. In the
joint comparison, select a timing subset separately for each competitor.
All its rounds for each admitted input must pass both the integer witnesses
and the full bitwise reference. Report eligible counts alongside times.

    bash hybrid_peers/build.sh
    python3 -IBu hybrid_peers/run.py --inputs gate2/new32 --manifest hybrid_gate/manifest.csv --output joint32
    python3 -IB hybrid_gate/joint.py
    bash gate_peers/build.sh
    python3 -IBu gate_peers/run.py --inputs gate2/new32 --manifest hybrid_gate/manifest.csv --output joint32v2

The first joint command tests v1. Only runs whose provenance lists the
block arm can compare the pooled gate against external libraries.
