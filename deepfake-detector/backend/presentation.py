"""Human-readable labels and date presentation for user-facing output."""

from datetime import datetime, timedelta, timezone

INDIA_TIME = timezone(timedelta(hours=5, minutes=30), name="IST")
MONTH_NAMES = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def _format_display_datetime(value):
    hour = value.hour % 12 or 12
    period = "AM" if value.hour < 12 else "PM"
    return (
        f"{value.day:02d} {MONTH_NAMES[value.month - 1]} {value.year:04d}, "
        f"{hour:02d}:{value.minute:02d} {period}"
    )


def format_timestamp(value):
    """Format an ISO timestamp stored in UTC as India Standard Time.

    Naive historical values follow the application's UTC storage convention.
    Invalid legacy values are shown as unavailable rather than being guessed.
    """
    if not value:
        return "Date unavailable"

    try:
        if isinstance(value, datetime):
            parsed = value
        else:
            text = str(value).replace("Z", "+00:00")
            parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError, OverflowError):
        return "Date unavailable"

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return _format_display_datetime(parsed.astimezone(INDIA_TIME))


def format_exif_datetime(value):
    """Format EXIF's camera-clock value without inventing a timezone."""
    if not value:
        return "Not present"

    text = str(value).strip()
    formats = (
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    )
    for pattern in formats:
        try:
            return _format_display_datetime(datetime.strptime(text, pattern))
        except ValueError:
            continue

    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError):
        return "Date unavailable"
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(INDIA_TIME)
    return _format_display_datetime(parsed)


def display_prediction(value):
    """Map persisted class labels to clear UI wording without changing the class."""
    if value == "FAKE":
        return "AI-generated"
    if value == "REAL":
        return "REAL"
    return str(value)
