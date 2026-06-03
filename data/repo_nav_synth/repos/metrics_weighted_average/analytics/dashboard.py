from analytics.aggregate import weighted_average


def summarize(rows):
    return {"average": weighted_average(rows)}
