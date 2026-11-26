from pathlib import Path


def to_absolute_path(path):
    return str(Path(path).expanduser().resolve())
