"""One-thread CPU spectrum, interval bounds and plans for the Saddledome pencil."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from fractions import Fraction
import resource

import numpy as np
from scipy.linalg import eigh

from case import N, setup, write_json, write_rows


def enclose_block(solver, matrix, vectors):
    """Each call consumes block rows of CSR, with full global column indices."""
    block = vectors.shape[1]
    lower, upper = np.empty_like(vectors), np.empty_like(vectors)
    for start in range(0, N, block):
        rc = solver.out.sparse_enclosure(
            block, solver.ip(matrix.indptr[start:]), solver.ip(matrix.indices),
            solver.dp(matrix.data), solver.dp(vectors),
            solver.dp(lower[start:]), solver.dp(upper[start:]))
        if rc:
            raise ArithmeticError("Sparse outward rounding failed")
    return lower, upper


def residual_block(solver, values, ax, bx):
    block = len(values)
    lower, upper = np.empty_like(ax[0]), np.empty_like(ax[0])
    scratch_b, scratch_r = np.empty(block), np.empty(block)
    for start in range(0, N, block):
        arrays = [v[start:] for v in (*ax, *bx, lower, upper)]
        rc = solver.out.residual_enclosure(
            block, solver.dp(values), *map(solver.dp, arrays),
            solver.dp(scratch_b), solver.dp(scratch_r))
        if rc:
            raise ArithmeticError("Residual outward rounding failed")
    return lower, upper


def directed_sum(terms, direction):
    """Bound every addition in a pairwise column reduction."""
    while len(terms) > 1:
        if len(terms) % 2:
            terms = np.vstack((terms, np.zeros(terms.shape[1])))
        terms = np.nextafter(terms[::2] + terms[1::2], direction)
    return terms[0]


def bounds(mass, x, values, residual):
    # Round magnitudes and the sum of their squares outwards after each operation.
    # A negative lower bound from nextafter(0, -inf) can be replaced by zero.
    worst = np.maximum(np.abs(residual[0]), np.abs(residual[1]))
    upper = np.nextafter(np.nextafter(worst * worst, np.inf) / mass, np.inf)
    lower = np.nextafter(np.nextafter(x * x, -np.inf) * mass, -np.inf)
    numerator = directed_sum(upper, np.inf)
    denominator = directed_sum(np.maximum(lower, 0), -np.inf)
    if not np.all(denominator > 0):
        raise ArithmeticError("Cannot bound the modal mass away from zero")
    radius = np.nextafter(np.sqrt(np.nextafter(numerator / denominator, np.inf)), np.inf)
    lo = np.nextafter(values - radius, -np.inf)
    hi = np.nextafter(values + radius, np.inf)
    if not np.isfinite([lo, hi]).all():
        raise ArithmeticError("Nonfinite interval")
    return radius, lo, hi


def witnesses(audit, matrices, x, values, start, enclosures, positions):
    for i, j in positions:
        offset = j - start
        if not 0 <= offset < enclosures[0][0].shape[1]:
            continue
        exact = []
        for matrix in matrices:
            row = slice(matrix.indptr[i], matrix.indptr[i + 1])
            exact.append(audit.exact_dot(matrix.data[row], x[matrix.indices[row], j]))
        exact.append(exact[0] - Fraction(float(values[j])) * exact[1])
        for value, (low, high) in zip(exact, enclosures):
            if not Fraction(float(low[i, offset])) <= value <= Fraction(float(high[i, offset])):
                raise ArithmeticError(f"Outward enclosure miss at ({i}, {j})")
        g, r = [audit.exact_dot(x[:, i], low[:, offset]) for low, _ in enclosures[1:]]
        yield dict(i=i, j=j, gram_ref=float(g).hex(), residual_ref=float(r).hex())


def plans(audit, widths):
    rows = []
    for call, right in (("orthogonality", "mx_lower"), ("residual", "residual_lower")):
        left_widths = [w["x"] for w in widths]
        right_widths = [w[right] for w in widths]
        costs = {}
        for width in (0, 32, 8):
            p = audit.plan(left_widths, right_widths, N, width)
            costs[width] = (p["padded_modular_work"] + 2 * len(audit.P) * N * p["fallback_outputs"]
                            + 350_000_000 * (p["rectangles"] - 1))
            rows.append(dict(call=call, bin=width, min_x=min(left_widths), max_x=max(left_widths),
                             min_right=min(right_widths), max_right=max(right_widths),
                             **p, proxy_cost=costs[width]))
        best, chosen = 0.94 * costs[0], 0
        for width in (32, 8):
            if costs[width] < best:
                best, chosen = costs[width], width
        for row in rows[-3:]:
            row["cpu_replay_selected"] = row["bin"] == chosen
    return rows


def main():
    args, solver, audit, k, m, environment = setup(__doc__, "gv")
    write_json(args.output / "environment.json", environment)
    print("Solving the complete generalized eigenproblem with LAPACK gv", flush=True)
    values, x = eigh(k.toarray(order="F"), m.toarray(order="F"), driver="gv",
                     overwrite_a=True, overwrite_b=True, check_finite=False)
    if not np.isfinite(values).all() or np.any(np.diff(values) < 0):
        raise ArithmeticError("Invalid spectrum")
    rng = np.random.default_rng(381868)
    grid = [(i * N // 10, j * N // 10) for i in range(10) for j in range(10)]
    positions = list(dict.fromkeys(grid + [tuple(map(int, ij)) for ij in rng.integers(0, N, (128, 2))]))
    left_ids = sorted({i for i, _ in positions})
    right_ids = sorted({j for _, j in positions})
    # Store only the full columns needed to replay the exact dense witnesses.
    # The layout is X[:,left_ids], then lower MX and lower residual for right_ids.
    sampled = np.empty((len(left_ids) + 2 * len(right_ids), N), dtype="<f8")
    sampled[:len(left_ids)] = x[:, left_ids].T
    diagonal = m.diagonal()[:, None]
    modes, widths, samples = [], [], []
    block = 137  # 3562 = 26 * 137, no zero extension or truncation.
    assert N % block == 0
    for start in range(0, N, block):
        columns = slice(start, start + block)
        vectors = np.ascontiguousarray(x[:, columns])
        ax = enclose_block(solver, k, vectors)
        bx = enclose_block(solver, m, vectors)
        residual = residual_block(solver, values[columns], ax, bx)
        for row_id, col in enumerate(right_ids, start=len(left_ids)):
            if start <= col < start + block:
                sampled[row_id] = bx[0][:, col - start]
                sampled[row_id + len(right_ids)] = residual[0][:, col - start]
        radius, lower, upper = bounds(diagonal, vectors, values[columns], residual)
        samples.extend(witnesses(audit, (k, m), x, values, start, (ax, bx, residual), positions))
        spans = [audit.widths_by_column(v) for v in (vectors, bx[0], residual[0])]
        for offset, (wx, wb, wr) in enumerate(zip(*spans)):
            index = start + offset
            widths.append(dict(index=index, x=wx, mx_lower=wb, residual_lower=wr))
            modes.append(dict(index=index, eigenvalue=values[index], radius=radius[offset],
                              lower=lower[offset], upper=upper[offset]))
        print(f"Checked {start + block}/{N} modes", flush=True)
    assert len(samples) == len(positions) and len(modes) == len(widths) == N
    write_rows(args.output / "intervals.csv", modes)
    write_rows(args.output / "widths.csv", widths)
    write_rows(args.output / "plans.csv", plans(audit, widths))
    write_rows(args.output / "exact-references.csv", samples)
    sampled.tofile(args.output / "sampled-vectors.bin")
    last, disjoint = -np.inf, 0
    for row in sorted(modes, key=lambda r: r["upper"]):
        if row["lower"] > last:
            last, disjoint = row["upper"], disjoint + 1
    radii = [row["radius"] for row in modes]
    report = dict(driver="gv", modes=N, min_eigenvalue=values[0], max_eigenvalue=values[-1],
                  min_mass=diagonal.min(), max_mass=diagonal.max(),
                  nearest_eigenvalue_radius_median=np.median(radii),
                  nearest_eigenvalue_radius_max=max(radii), disjoint_intervals=disjoint,
                  checked_sparse_and_residual_entries=3 * len(samples),
                  exact_dense_dot_references=2 * len(samples),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(args.output / "summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
