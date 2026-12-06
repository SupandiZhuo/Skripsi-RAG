"""Human-readable elapsed time and conservative work-unit ETA, independent of UI."""
import math


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def remaining_text(done: int, total: int, elapsed: float, last_completion: float | None) -> str:
    """Do not extrapolate from a single item or show a false zero while busy."""
    if total and done >= total:
        return "Finalizing"
    if done < 2 or last_completion is None or last_completion < 1 or total <= 0:
        return "Calculating…"
    remaining = last_completion / done * total - elapsed
    if remaining <= 0:
        return "Re-estimating…"
    return "~" + format_duration(math.ceil(remaining))
