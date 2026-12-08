from pathlib import Path

from PIL import ExifTags, Image


def extract_metadata(path, original_filename):
    """Read image properties without changing the uploaded original."""
    image_path = Path(path)
    with Image.open(image_path) as image:
        exif = {}
        try:
            for key, value in image.getexif().items():
                tag = ExifTags.TAGS.get(key, str(key))
                if isinstance(value, bytes):
                    value = value.decode("utf-8", "replace")
                exif[tag] = str(value)[:500]
        except Exception:
            exif = {}

        size = image_path.stat().st_size
        capture_time = exif.get("DateTimeOriginal") or exif.get("DateTime")
        return {
            "filename": Path(original_filename).name,
            "format": image.format or image_path.suffix.lstrip(".").upper(),
            "width": image.width,
            "height": image.height,
            "dimensions": f"{image.width} ? {image.height}",
            "file_size": size,
            "file_size_human": f"{size / 1024:.1f} KB",
            "color_mode": image.mode,
            "exif": exif,
            "exif_datetime": capture_time,
            "metadata_note": (
                "EXIF fields may be absent, altered, or inaccurate. Missing metadata is not "
                "evidence of manipulation. Camera capture time may not include a timezone."
            ),
        }
