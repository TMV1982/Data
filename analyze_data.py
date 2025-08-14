#!/usr/bin/env python3

import csv
import os
import sys
import math
import re
from collections import Counter, defaultdict
from statistics import mean, median, stdev, StatisticsError, quantiles, fmean
from typing import List, Dict, Optional, Tuple, Any

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}

NUMERIC_RE = re.compile(r"^\s*-?\d+(?:\.\d+)?\s*$")
RANGE_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)\s*$")


class ColumnAccumulator:
    def __init__(self, name: str) -> None:
        self.name = name
        self.missing_count = 0
        self.non_missing_count = 0
        self.parsed_numeric_count = 0
        self.non_numeric_value_count = 0
        self.freq: Counter[str] = Counter()
        self.numeric_series: List[Optional[float]] = []  # aligned to row index
        self.sample_values: List[str] = []

    def append(self, raw_value: str) -> None:
        text = (raw_value or "").strip()
        lowered = text.lower()
        if lowered in MISSING_TOKENS:
            self.missing_count += 1
            self.numeric_series.append(None)
            return

        self.non_missing_count += 1

        # Numeric single value
        if NUMERIC_RE.match(text):
            try:
                value = float(text.replace(",", ""))
                self.parsed_numeric_count += 1
                self.numeric_series.append(value)
                return
            except ValueError:
                pass

        # Numeric range (take midpoint)
        m = RANGE_RE.match(text)
        if m:
            try:
                a = float(m.group(1).replace(",", ""))
                b = float(m.group(2).replace(",", ""))
                value = (a + b) / 2.0
                self.parsed_numeric_count += 1
                self.numeric_series.append(value)
                return
            except ValueError:
                pass

        # Non-numeric value fallback
        self.non_numeric_value_count += 1
        self.freq[text] += 1
        self.numeric_series.append(None)
        if len(self.sample_values) < 5 and text not in self.sample_values:
            self.sample_values.append(text)

    def is_mostly_numeric(self, threshold: float = 0.8) -> bool:
        if self.non_missing_count == 0:
            return False
        return (self.parsed_numeric_count / max(1, self.non_missing_count)) >= threshold


def safe_stdev(values: List[float]) -> Optional[float]:
    try:
        return stdev(values)
    except StatisticsError:
        return None


def percentile_summary(values: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not values:
        return (None, None, None)
    try:
        qs = quantiles(values, n=4, method="inclusive")  # returns [Q1, Q2, Q3] without min/max
        return (qs[0], qs[1], qs[2])
    except Exception:
        # Fallback approximate using sorting and manual indexing
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        q1_idx = max(0, (n - 1) * 1 // 4)
        q2_idx = max(0, (n - 1) * 2 // 4)
        q3_idx = max(0, (n - 1) * 3 // 4)
        return (sorted_vals[q1_idx], sorted_vals[q2_idx], sorted_vals[q3_idx])


def pearson_correlation(x: List[Optional[float]], y: List[Optional[float]]) -> Optional[float]:
    xx: List[float] = []
    yy: List[float] = []
    for a, b in zip(x, y):
        if a is None or b is None:
            continue
        xx.append(a)
        yy.append(b)
    n = len(xx)
    if n < 3:
        return None
    mean_x = fmean(xx)
    mean_y = fmean(yy)
    num = 0.0
    sum_sq_x = 0.0
    sum_sq_y = 0.0
    for a, b in zip(xx, yy):
        da = a - mean_x
        db = b - mean_y
        num += da * db
        sum_sq_x += da * da
        sum_sq_y += db * db
    denom = math.sqrt(sum_sq_x) * math.sqrt(sum_sq_y)
    if denom == 0.0:
        return None
    return num / denom


def summarize_file(csv_path: str, out_dir: str) -> str:
    base = os.path.basename(csv_path)
    report_path = os.path.join(out_dir, f"{os.path.splitext(base)[0]}_summary.txt")

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            header = []
        if not header:
            raise RuntimeError(f"No header found in {csv_path}")

        columns = [ColumnAccumulator(name) for name in header]
        row_count = 0
        for row in reader:
            row_count += 1
            # Normalize row length
            if len(row) < len(columns):
                row = row + [""] * (len(columns) - len(row))
            elif len(row) > len(columns):
                row = row[: len(columns)]
            for col_acc, cell in zip(columns, row):
                col_acc.append(cell)

    # Determine column types
    numeric_columns = [c for c in columns if c.is_mostly_numeric()]
    categorical_columns = [c for c in columns if not c.is_mostly_numeric()]

    # Build report
    lines: List[str] = []
    lines.append(f"File: {base}")
    try:
        size_bytes = os.path.getsize(csv_path)
    except OSError:
        size_bytes = 0
    lines.append(f"Size: {size_bytes} bytes")
    lines.append(f"Rows (excluding header): {row_count}")
    lines.append(f"Columns: {len(columns)}")
    lines.append("")

    lines.append("Column overview:")
    for c in columns:
        dtype = "numeric" if c in numeric_columns else "categorical"
        missing_pct = (c.missing_count / max(1, row_count)) * 100.0
        lines.append(
            f"- {c.name}: {dtype} | missing: {c.missing_count} ({missing_pct:.2f}%) | non-missing: {c.non_missing_count}"
        )
    lines.append("")

    if numeric_columns:
        lines.append("Numeric columns summary:")
        for c in numeric_columns:
            vals = [v for v in c.numeric_series if v is not None]
            if not vals:
                lines.append(f"- {c.name}: no numeric data")
                continue
            min_v = min(vals)
            max_v = max(vals)
            try:
                mean_v = fmean(vals)
            except StatisticsError:
                mean_v = None
            std_v = safe_stdev(vals)
            q1, q2, q3 = percentile_summary(vals)
            lines.append(
                (
                    f"- {c.name}: count={len(vals)} min={min_v:.4g} Q1={q1:.4g} median={q2:.4g} "
                    f"Q3={q3:.4g} max={max_v:.4g} mean={(mean_v if mean_v is not None else float('nan')):.4g} "
                    f"std={(std_v if std_v is not None else float('nan')):.4g}"
                )
            )
        lines.append("")

    if categorical_columns:
        lines.append("Categorical columns summary (top 10):")
        for c in categorical_columns:
            if c.non_missing_count == 0:
                lines.append(f"- {c.name}: all missing")
                continue
            unique_count = len(c.freq)
            most_common = c.freq.most_common(10)
            preview = ", ".join([f"{val}({cnt})" for val, cnt in most_common])
            lines.append(f"- {c.name}: unique={unique_count} | top: {preview}")
        lines.append("")

    # Correlations
    if len(numeric_columns) >= 2:
        lines.append("Top numeric correlations (absolute, up to 15):")
        corr_list: List[Tuple[float, str, str]] = []
        for i in range(len(numeric_columns)):
            for j in range(i + 1, len(numeric_columns)):
                a = numeric_columns[i]
                b = numeric_columns[j]
                r = pearson_correlation(a.numeric_series, b.numeric_series)
                if r is None or math.isnan(r):
                    continue
                corr_list.append((abs(r), a.name, b.name))
        corr_list.sort(reverse=True, key=lambda t: t[0])
        for k, (abs_r, a_name, b_name) in enumerate(corr_list[:15], start=1):
            lines.append(f"{k:2d}. |r|={abs_r:.4f} between {a_name} and {b_name}")
        if not corr_list:
            lines.append("No valid correlations computed (insufficient data or zero variance)")
        lines.append("")

    # Simple domain-aware notes
    name_map = {c.name.lower(): c for c in columns}
    if "survived" in name_map and name_map["survived"].is_mostly_numeric():
        surv_col = name_map["survived"]
        ys = [v for v in surv_col.numeric_series if v is not None]
        zeros = sum(1 for v in ys if v == 0)
        ones = sum(1 for v in ys if v == 1)
        lines.append(f"Target-like column 'Survived': 0={zeros}, 1={ones}")
        lines.append("")
    if "species" in name_map:
        species_col = name_map["species"]
        if species_col.freq:
            lines.append("Species distribution:")
            for val, cnt in species_col.freq.most_common():
                lines.append(f"- {val}: {cnt}")
            lines.append("")
    if "price" in name_map and name_map["price"].is_mostly_numeric():
        price_col = name_map["price"]
        pv = [v for v in price_col.numeric_series if v is not None]
        if pv:
            lines.append(
                f"Price summary: count={len(pv)} min={min(pv):.4g} median={median(pv):.4g} max={max(pv):.4g}"
            )
            lines.append("")

    # Write report
    os.makedirs(out_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as outf:
        outf.write("\n".join(lines) + "\n")

    return report_path


def discover_csvs(root_dir: str) -> List[str]:
    items = []
    for entry in os.listdir(root_dir):
        if entry.lower().endswith(".csv"):
            items.append(os.path.join(root_dir, entry))
    return sorted(items)


def main(argv: List[str]) -> int:
    root = "/workspace" if os.path.exists("/workspace") else os.getcwd()
    out_dir = os.path.join(root, "reports")

    targets: List[str] = []
    if len(argv) > 1:
        for p in argv[1:]:
            abs_p = p if os.path.isabs(p) else os.path.join(root, p)
            if os.path.isfile(abs_p) and abs_p.lower().endswith(".csv"):
                targets.append(abs_p)
    else:
        targets = discover_csvs(root)

    if not targets:
        print("No CSV files found to analyze.")
        return 1

    print(f"Analyzing {len(targets)} file(s):")
    for t in targets:
        print(f"- {os.path.basename(t)}")
    print("")

    generated_reports: List[str] = []
    for csv_path in targets:
        try:
            report_path = summarize_file(csv_path, out_dir)
            generated_reports.append(report_path)
            print(f"Generated: {report_path}")
        except Exception as e:
            print(f"Error analyzing {csv_path}: {e}")

    print("")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))