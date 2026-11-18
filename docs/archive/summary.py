"""Recalculate the paired validation means using only the archived per-video CSV."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def main():
    groups = defaultdict(list)
    with Path(__file__).with_name("paired_videos.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            groups[row["dataset"]].append(row)

    print("Weights       J (%)    F (%)   J&F (%)  BIoU (%)")
    for weights in ("baseline", "old_v2", "new_v3"):
        scores = []
        for metric in ("J", "F", "JF", "BIoU"):
            column = f"{weights}_{metric}"
            means = (fmean(float(row[column]) for row in videos) for videos in groups.values())
            scores.append(100 * fmean(means))
        print(weights.ljust(10), *(f"{score:8.4f}" for score in scores))


if __name__ == "__main__":
    main()
