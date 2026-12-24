"""Held-out game seed intervals shared by v7 collection and AutoNet training."""

FORBID = ("7120000-7120999,7993000-7993999,9100000-9100999,5400000-5400999,"
          "8700000-8700999,8050000-8050999,9600000-9600999,9700000-9719999")


def seed_ranges(spec):
    ranges = []
    for item in spec.split(",") if spec else ():
        limits = [int(x) for x in item.strip().split("-")]
        if len(limits) not in (1, 2) or limits[0] > limits[-1] or limits[0] < 0:
            raise ValueError(f"Invalid forbidden seed range: {item}")
        ranges.append((limits[0], limits[-1]))
    return ranges
