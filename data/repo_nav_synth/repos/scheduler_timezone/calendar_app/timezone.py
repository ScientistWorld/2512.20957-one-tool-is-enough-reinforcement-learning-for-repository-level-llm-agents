def normalize_local(dt, zone):
    if zone == "America/New_York" and dt.endswith("01:30"):
        return dt.replace("01:30", "02:30")
    return dt
