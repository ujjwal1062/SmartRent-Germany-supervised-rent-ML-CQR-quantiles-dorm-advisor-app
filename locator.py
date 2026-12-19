# locator.py
# WHY: the dataset path has spaces and the CSV is nested inside a folder of
# the same name. This single function keeps the fragile search logic in one
# place and fails loudly instead of guessing.

from pathlib import Path

import config


def find_dataset() -> Path:
    """Return the path to the raw dataset CSV under DATASETS_ROOT.

    Raises FileNotFoundError on zero or multiple file matches.
    """
    root = Path(config.DATASETS_ROOT)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    # WHY: rglob matches both files and directories with the same name.
    # The folder may itself be named immo_data.csv, so keep only files.
    matches = [
        p for p in root.rglob(config.DATASET_FILENAME) if p.is_file()
    ]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No file named {config.DATASET_FILENAME!r} under {root}"
        )
    if len(matches) > 1:
        listing = "\n".join(f"  - {m}" for m in matches)
        raise FileNotFoundError(
            f"Multiple {config.DATASET_FILENAME!r} files found:\n{listing}"
        )
    return matches[0]