"""Settings for running on small free servers. Off by default: on your own machine nothing here applies."""
import os


def on():
    return os.getenv("HOSTED") == "1"


def limits():
    """Free servers are small and shared, so a public copy accepts less than your own machine does."""
    if on():
        return {"mb": 25, "minutes": 30, "per_person": 5, "in_total": 40, "signups_a_day": 25}
    return {"mb": 500, "minutes": 360, "per_person": None, "in_total": None, "signups_a_day": None}


def site_addresses():
    """Addresses the website is served from, when that isn't this server. Comma separated."""
    return {a.strip().rstrip("/") for a in os.getenv("SITE_URL", "").split(",") if a.strip()}
