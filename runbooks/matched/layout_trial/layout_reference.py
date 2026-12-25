"""Integer reference for layout selection using only scanned widths."""
from collections import defaultdict


def groups(widths):
    bins = defaultdict(list)
    for width in widths:
        bins[(width+31)//32].append(width)
    return [(max(block), (len(block)+15)//16) for block in bins.values()]


def reference_plan(left, right, k):
    rows, cols = groups(left), groups(right)
    if len(rows) == len(cols) == 1:
        return "global"
    guard = (k-1).bit_length()+1
    grouped = sum(max(108, r*c)*(a+b+guard) for a, r in rows for b, c in cols if a and b)
    tiles = ((len(left)+15)//16)*((len(right)+15)//16)
    uniform = max(108, tiles)*(max(left)+max(right)+guard)
    return "group32" if 100*grouped < 94*uniform else "global"
