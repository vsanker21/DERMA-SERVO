from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)


def download_file(
    url: str,
    dest: Path,
    chunk_size: int = 8192,
    timeout: int = 120,
    skip_if_exists: bool = True,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if skip_if_exists and dest.exists() and dest.stat().st_size > 0:
        logger.info("Skipping existing %s", dest)
        return dest

    logger.info("Downloading %s -> %s", url, dest)
    headers = {
        "User-Agent": "DERMA-SERVO-Research/0.1 (pre-clinical; +https://github.com)"
    }
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with dest.open("wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    return dest


def download_many(
    items: list[tuple[str, Path]],
    skip_if_exists: bool = True,
) -> list[Path]:
    paths = []
    for url, dest in items:
        try:
            paths.append(download_file(url, dest, skip_if_exists=skip_if_exists))
        except Exception as e:
            logger.warning("Failed %s: %s", url, e)
    return paths
