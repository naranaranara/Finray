"""Independent queries from the initial state."""


def prediction_record(folder):
    """Locate the current completion record or an archived rollout record."""
    current = folder / "prediction.json"
    legacy = folder / "rollout.json"
    return legacy if not current.exists() and legacy.exists() else current
