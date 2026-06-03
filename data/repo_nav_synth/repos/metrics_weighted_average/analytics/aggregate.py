def weighted_average(rows):
    total = sum(row["value"] for row in rows)
    return total / len(rows)
