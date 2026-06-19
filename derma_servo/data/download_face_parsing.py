from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

from derma_servo.data.download_utils import download_file

logger = logging.getLogger(__name__)

# CelebAMask-HQ official Google Drive id (face parsing labels)
CELEBA_MASKEDRIVE_ID = "1ebSREBFkyr1SraTDvYDiP7NqSPPjeU82"


def download_celeba_mask_hq(
    out_dir: Path,
    gdrive_file_id: str = CELEBA_MASKEDRIVE_ID,
    extract: bool = True,
) -> dict[str, str | int]:
    """Download CelebAMask-HQ annotation zip via gdown for face-parsing / no-fire zones."""
    try:
        import gdown
    except ImportError as e:
        raise ImportError("Install gdown: pip install gdown") from e

    celeba_dir = out_dir / "celeba_mask_hq"
    celeba_dir.mkdir(parents=True, exist_ok=True)
    zip_path = celeba_dir / "CelebAMask-HQ.zip"

    url = f"https://drive.google.com/uc?id={gdrive_file_id}"
    if not zip_path.exists():
        gdown.download(url, str(zip_path), quiet=False)

    extracted = 0
    if extract and zip_path.exists():
        extract_dir = celeba_dir / "CelebAMask-HQ"
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            zf.extractall(extract_dir)
            extracted = len(members)

    manifest = {
        "zip_path": str(zip_path),
        "extracted_files": extracted,
        "gdrive_id": gdrive_file_id,
    }
    with (celeba_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
