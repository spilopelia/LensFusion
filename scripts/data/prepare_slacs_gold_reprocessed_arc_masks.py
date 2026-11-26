#!/usr/bin/env python3
"""Convert upstream SLACS Gold FITS arc masks to canonical NPY arc support.

The reprocessed dataset stores ``cutout_cr_mask_arcs.fits`` with FITS
``MASKPOL`` metadata.  The inference operator's ``arc_mask_type=file`` path
expects an NPY array whose non-zero pixels are the selected arc support.

Run once after staging the GitHub data, e.g.::

    python scripts/data/prepare_slacs_gold_reprocessed_arc_masks.py \
      --dataset-root /home/user/ckwan1/ml_project/strong_lensing_dataset/observation_slacs_gold_reprocessed

For every ``slacs*/f814W/cutout_cr_mask_arcs.fits`` this writes
``cutout_cr_sci_arc_mask.npy`` in the same directory.  Existing files are
accepted only when numerically identical unless ``--overwrite`` is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits


def _arc_support_from_fits(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        hdu = None
        for candidate in hdul:
            if getattr(candidate, "data", None) is not None:
                arr = np.asarray(candidate.data)
                if arr.ndim == 2:
                    hdu = candidate
                    break
        if hdu is None:
            raise ValueError(f"No 2-D mask HDU found in {path}")
        arr = np.asarray(hdu.data)
        maskpol = str(hdu.header.get("MASKPOL", "")).strip().lower().replace(" ", "")

    if maskpol in {"true=excluded", "1=excluded", "nonzero=excluded"}:
        selected = arr == 0
    elif maskpol in {"true=arc", "1=arc", "nonzero=arc", "true=included", "1=included"}:
        selected = arr != 0
    else:
        raise ValueError(
            f"Unsupported or missing MASKPOL={maskpol!r} in {path}; refusing to guess polarity"
        )

    selected = np.asarray(selected, dtype=np.uint8)
    if selected.ndim != 2:
        raise ValueError(f"Expected 2-D mask, got {selected.shape} in {path}")
    count = int(selected.sum())
    if count < 5:
        raise ValueError(f"Arc support has only {count} selected pixels in {path}")
    if float(selected.mean()) > 0.5:
        raise ValueError(
            f"Arc support covers {float(selected.mean()):.1%} of {path}; inspect MASKPOL before use"
        )
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = args.dataset_root.expanduser().resolve()
    sources = sorted(root.glob("slacs*/f814W/cutout_cr_mask_arcs.fits"))
    if not sources:
        raise FileNotFoundError(f"No slacs*/f814W/cutout_cr_mask_arcs.fits files found under {root}")

    written = 0
    identical = 0
    for source in sources:
        selected = _arc_support_from_fits(source)
        output = source.with_name("cutout_cr_sci_arc_mask.npy")
        if output.exists():
            old = np.asarray(np.load(output, allow_pickle=False))
            if np.array_equal(old.astype(bool), selected.astype(bool)):
                identical += 1
                print(f"[identical] {output}  arc_pixels={int(selected.sum())}")
                continue
            if not args.overwrite:
                raise RuntimeError(
                    f"Refusing to replace different existing arc mask {output}; use --overwrite intentionally"
                )
        np.save(output, selected)
        written += 1
        print(f"[written]   {output}  arc_pixels={int(selected.sum())}")

    print(f"Prepared {len(sources)} masks: written={written}, already_identical={identical}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
