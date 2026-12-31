"""Length-aware batch partitioning; each input appears exactly once."""
from bisect import bisect_left


ROWS = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def partition(order, widths, limit, overhead=1024):
    """Merge neighboring equal-width groups when padding costs less than a launch."""
    if not order:
        return []
    bins = []
    for i in order:
        if not bins or widths[bins[-1][0]] != widths[i] or len(bins[-1]) >= limit:
            bins.append([])
        bins[-1].append(i)

    def cost(group):
        count = ROWS[bisect_left(ROWS, len(group))]
        return count * max(widths[i] for i in group) + overhead

    groups = []
    for group in bins:
        if groups and len(groups[-1]) + len(group) <= limit:
            merged = groups[-1] + group
            if cost(merged) <= cost(groups[-1]) + cost(group):
                groups[-1] = merged
                continue
        groups.append(group)
    return groups
