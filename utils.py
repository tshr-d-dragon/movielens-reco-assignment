import io
import logging
import zipfile
from pathlib import Path

import requests

from config import DATA_DIR, MOVIELENS_URL

logger = logging.getLogger(__name__)


def download_movielens_data(
    target_dir: Path = DATA_DIR,
) -> None:
    """Download and extract MovieLens ml-latest-small if not already present."""
    if (target_dir / "movies.csv").exists():
        logger.info("MovieLens data already exists at %s", target_dir)
        return

    logger.info("Downloading MovieLens data from %s …", MOVIELENS_URL)
    resp = requests.get(MOVIELENS_URL, timeout=120)
    resp.raise_for_status()

    target_dir.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.namelist():
            # ml-latest-small/ is the root folder inside the zip
            parts = Path(member).parts
            if len(parts) < 2:
                continue
            relative = Path(*parts[1:])
            dest = target_dir / relative
            if member.endswith("/"):
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))

    logger.info("MovieLens data extracted to %s", target_dir)
