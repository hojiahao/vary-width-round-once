"""CPU reference for the signed INT8 prime-power basis. Python 3.9+, no CUDA."""

import argparse
import csv
import math
import random
from bisect import bisect_right
from itertools import combinations, product
from pathlib import Path


WORD = 1 << 32
INT32_MAX = (1 << 31) - 1
SLAB = (INT32_MAX // 128**2 // 32) * 32


def make_basis(raise_powers):
    """Return descending moduli and valid periods for odd moduli."""
    channels = []
    for p in range(251, 1, -1):
        if any(p % d == 0 for d in range(2, math.isqrt(p) + 1)):
            continue
        m = p
        while raise_powers and m * p <= 256:
            m *= p
        channels.append((m, m - m // p if p != 2 else 0))
    return sorted(channels, reverse=True)


def encode(odd, shift, m, period):
    """Signed odd significand times 2**shift after row/column scaling."""
    if period == 0:
        r = 0 if shift >= m.bit_length() - 1 else (odd << shift) & (m - 1)
    else:
        high, low = divmod(abs(odd), WORD)
        folded = high * (WORD % m) + low % m
        assert folded < WORD
        r = (folded % m) * pow(2, shift % period, m) % m
        if odd < 0:
            r = (-r) % m
    # Preserve the existing mod-2 convention. +128 is not representable.
    if r > m // 2 or (m == 256 and r == 128):
        r -= m
    return r


def word_madd(x, a, digit, words):
    """x + a * digit with base-2**32 carries, as in the CUDA tables and Garner."""
    carry = result = 0
    for j in range(words):
        a, aj = divmod(a, WORD)
        x, xj = divmod(x, WORD)
        total = aj * digit + xj + carry
        assert total < 1 << 64
        carry, out = divmod(total, WORD)
        result |= out << (32 * j)
    assert not (a or x or carry)
    return result


def make_tables(basis):
    moduli = [m for m, _ in basis]
    assert len(moduli) == 54
    assert all(math.gcd(m, n) == 1 for m, n in combinations(moduli, 2))
    words = (math.prod(moduli).bit_length() + 31) // 32
    prefixes, inverses = [1], []
    for m in moduli:
        previous = prefixes[-1]
        inv = pow(previous, -1, m)
        assert previous * inv % m == 1
        inverses.append(inv)
        prefixes.append(word_madd(0, previous, m, words))
        assert prefixes[-1] == previous * m
    return prefixes, inverses


def channels(prefixes, doubled_bound):
    if doubled_bound == 0:
        return 0
    q = bisect_right(prefixes, doubled_bound)
    return q if q < len(prefixes) else None


def recover(residues, basis, prefixes, inverses):
    x = 0
    for t, r in enumerate(residues):
        m = basis[t][0]
        digit = (r - x % m) * inverses[t] % m
        words = (prefixes[t + 1].bit_length() + 31) // 32
        x = word_madd(x, prefixes[t], digit, words)
        assert 0 <= x < prefixes[t + 1] and x % m == r
    modulus = prefixes[len(residues)]
    if 2 * x == modulus:
        raise ValueError("uncertified midpoint")
    return x - modulus if 2 * x > modulus else x


def check_channels(basis, prefixes, inverses):
    count = 0
    for q, (m, period) in enumerate(basis, 1):
        if period:
            assert pow(2, period, m) == 1
        for shift in range(2098):
            # 2097 is the largest possible gap between occupied binary64 bits.
            sig = (1 << min(53, 2098 - shift)) - 1
            for odd in (sig, -sig):
                value = encode(odd, shift, m, period)
                assert -128 <= value <= 127 and (value - (odd << shift)) % m == 0
        p = prefixes[q]
        assert channels(prefixes, p - 1) == q
        expected = q + 1 if q < len(basis) else None
        assert channels(prefixes, p) == channels(prefixes, p + 1) == expected
        limit = (p - 1) // 2
        probes = {0, 1, -1, limit, -limit}
        for bit in range(32, limit.bit_length(), 32):
            for x in ((1 << bit) - 1, 1 << bit, (1 << bit) + 1):
                if x <= limit:
                    probes.update((x, -x))
        for x in probes:
            residues = [x % n for n, _ in basis[:q]]
            assert recover(residues, basis, prefixes, inverses) == x
            count += 1
        if p % 2 == 0:
            # +/-p/2 produce identical residues. Never silently choose a sign.
            residues = [p // 2 % n for n, _ in basis[:q]]
            try:
                recover(residues, basis, prefixes, inverses)
            except ValueError:
                pass
            else:
                raise AssertionError("ambiguous midpoint accepted")
    return count


def residue_sum(products, m):
    total = partial = 0
    for j, term in enumerate(products, 1):
        partial += term
        if j % SLAB == 0:
            assert abs(partial) <= INT32_MAX
            total = (total + partial % m) % m
            partial = 0
    assert abs(partial) <= INT32_MAX
    return (total + partial % m) % m


def check_dots(basis, prefixes, inverses):
    """Generate binary64-exact factors of varied widths, with a unit low bit."""
    rng = random.Random(20261222)

    def row(width, k):
        values = [(1, 0), (-1, width - 1)]
        for _ in range(k - 2):
            shift = rng.randrange(width)
            sig = rng.getrandbits(min(53, width - shift)) | 1
            values.append((rng.choice((-sig, sig)), shift))
        return values

    accepted = fallback = 0
    for width in range(1, 369):
        k = rng.randrange(3, 15)
        a, b = width, rng.randrange(1, 54)
        # Consume the same random draws even when only one basis needs fallback.
        left, right = row(a, k), row(b, k)
        bound = 2 * k * ((1 << a) - 1) * ((1 << b) - 1)
        q = channels(prefixes, bound)
        if q is None:
            assert prefixes[-1] <= bound
            fallback += 1
            continue
        assert prefixes[q - 1] <= bound < prefixes[q]
        exact = sum((x << i) * (y << j) for (x, i), (y, j) in zip(left, right))
        targets = []
        for m, period in basis[:q]:
            terms = (encode(*x, m, period) * encode(*y, m, period)
                     for x, y in zip(left, right))
            targets.append(residue_sum(terms, m))
            assert targets[-1] == exact % m
        assert recover(targets, basis, prefixes, inverses) == exact
        accepted += 1
    return accepted, fallback


def check_slabs():
    assert SLAB == 131040
    assert encode(1, 7, 256, 0) == encode(-1, 7, 256, 0) == -128
    assert 131071 * 128**2 <= INT32_MAX < 131072 * 128**2
    assert 137438 * 125**2 <= INT32_MAX < 137439 * 125**2
    for m, term in ((256, 128**2), (256, -128 * 127), (251, 125**2), (251, -125**2)):
        for k in (SLAB - 1, SLAB, SLAB + 1, 131071, 131072, 137438, 137439, 2 * SLAB + 3):
            # A final unit fixes the scan scale even for repeated terms 128*128.
            terms = (term if i < k else 1 for i in range(k + 1))
            assert residue_sum(terms, m) == (k * term + 1) % m


def replay_widths(folder, old, new):
    """Compare logical modular multiply counts for fixed partitions, not timings."""
    paths = sorted(folder.glob("*.widths.csv"))
    if not paths:
        raise FileNotFoundError(f"No width histograms in {folder}")
    print("input,bin,old_logical_macs,new_logical_macs,reduction_pct")
    for path in paths:
        with path.open(newline="") as f:
            entries = list(csv.DictReader(f))
        for size in (0, 8, 32):
            groups = {"A_row": {}, "B_col": {}}
            for entry in entries:
                side = groups[entry["side"]]
                width = int(entry["width"])
                key = (width + size - 1) // size if size else 0
                count, peak = side.get(key, (0, 0))
                side[key] = count + int(entry["count"]), max(width, peak)
            rows, cols = groups["A_row"].values(), groups["B_col"].values()
            k = sum(n for n, _ in rows)
            assert k == sum(n for n, _ in cols) == int(path.name.split("_")[1])
            assert k <= SLAB
            before = after = 0
            for (m, a), (n, b) in product(rows, cols):
                bound = 2 * k * ((1 << a) - 1) * ((1 << b) - 1)
                qo, qn = channels(old, bound), channels(new, bound)
                assert qo is not None and qn is not None and qn <= qo
                before += m * n * k * qo
                after += m * n * k * qn
            print(f"{path.name},{size},{before},{after},{100*(before-after)/before:.5f}")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep all arithmetic checks enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=Path, help="optional directory of ETH square histograms")
    args = parser.parse_args()
    check_slabs()
    print(f"split_K={SLAB}, slab checks passed")
    products = []
    for name, powers in (("primes", False), ("prime_powers", True)):
        basis = make_basis(powers)
        prefixes, inverses = make_tables(basis)
        products.append(prefixes)
        probes = check_channels(basis, prefixes, inverses)
        dots, skipped = check_dots(basis, prefixes, inverses)
        print(f"{name}: channels={len(basis)}, log2(P)={math.log2(prefixes[-1]):.8f}, "
              f"bits={prefixes[-1].bit_length()}, q(2^334)={channels(prefixes, 1 << 334)}, "
              f"prefix witnesses={probes}, certified dots={dots}, fallback={skipped}")
    old, new = products
    assert all(a <= b for a, b in zip(old, new))
    assert all(channels(old, 1 << t) is None and channels(new, 1 << t) is not None
               for t in range(335, 363))
    if args.widths:
        replay_widths(args.widths, old, new)


if __name__ == "__main__":
    main()
