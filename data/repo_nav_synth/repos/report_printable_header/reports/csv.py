def convert_csv(rows):
    return "\n".join(row["name"] for row in rows)
