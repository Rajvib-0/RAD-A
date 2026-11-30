"""Automatic dataset acquisition and leak-free Dev/Test splitting for CelebA-HQ and FFHQ."""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image
from tqdm import tqdm


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def _prepare_celebahq(data_dir: Path, dev_size: int, test_size: int, image_size: int) -> None:
    """Stream CelebA-HQ 512x512 from HuggingFace into disjoint dev/ and test/ directories."""
    from datasets import load_dataset

    dev_dir = data_dir / "dev"
    test_dir = data_dir / "test"
    dev_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    existing_dev = _list_images(dev_dir)
    existing_test = _list_images(test_dir)
    if len(existing_dev) >= dev_size and len(existing_test) >= test_size:
        return

    total_needed = dev_size + test_size
    print(f"[Dataset] Streaming CelebA-HQ ({dev_size} dev + {test_size} test) from HuggingFace...")
    ds = load_dataset("edgarcancinoe/celebahq_512_id_clusters", split="train", streaming=True)

    seen = 0
    for idx, row in enumerate(tqdm(ds, total=total_needed, desc="Downloading CelebA-HQ")):
        if seen >= total_needed:
            break
        img = row.get("image")
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        if img.size != (image_size, image_size):
            img = img.resize((image_size, image_size), Image.BICUBIC)

        if seen < dev_size:
            out_path = dev_dir / f"celebahq_dev_{seen:05d}.png"
        else:
            out_path = test_dir / f"celebahq_test_{seen - dev_size:05d}.png"

        if not out_path.exists():
            img.save(out_path)
        seen += 1


def _prepare_ffhq(data_dir: Path, dev_size: int, test_size: int, image_size: int) -> None:
    """Download FFHQ via kagglehub (or HuggingFace fallback) into disjoint dev/ and test/ directories."""
    dev_dir = data_dir / "dev"
    test_dir = data_dir / "test"
    dev_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    existing_dev = _list_images(dev_dir)
    existing_test = _list_images(test_dir)
    if len(existing_dev) >= dev_size and len(existing_test) >= test_size:
        return

    total_needed = dev_size + test_size
    raw_imgs: List[Path] = []

    # Try kagglehub first (vincenttu/mini-ffhq-512 or full FFHQ if available)
    try:
        import kagglehub
        print("[Dataset] Fetching FFHQ via kagglehub (arnaud58/flickrfaceshq-dataset-ffhq)...")
        try:
            kpath = Path(kagglehub.dataset_download("arnaud58/flickrfaceshq-dataset-ffhq"))
        except Exception:
            print("[Dataset] Falling back to kagglehub vincenttu/mini-ffhq-512...")
            kpath = Path(kagglehub.dataset_download("vincenttu/mini-ffhq-512"))
        raw_imgs = _list_images(kpath)
    except Exception as exc:
        print(f"[Dataset] kagglehub unavailable ({exc}); streaming FFHQ from HuggingFace...")

    if raw_imgs:
        selected = raw_imgs[:total_needed]
        for seen, src in enumerate(tqdm(selected, desc="Preparing FFHQ splits")):
            out_path = (
                dev_dir / f"ffhq_dev_{seen:05d}.png"
                if seen < dev_size
                else test_dir / f"ffhq_test_{seen - dev_size:05d}.png"
            )
            if not out_path.exists():
                im = Image.open(src).convert("RGB")
                if im.size != (image_size, image_size):
                    im = im.resize((image_size, image_size), Image.BICUBIC)
                im.save(out_path)
        return

    # HuggingFace streaming fallback for FFHQ
    from datasets import load_dataset
    ds = load_dataset("merkol/ffhq-256", split="train", streaming=True)
    seen = 0
    for row in tqdm(ds, total=total_needed, desc="Streaming FFHQ from HuggingFace"):
        if seen >= total_needed:
            break
        img = row.get("image")
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
        out_path = (
            dev_dir / f"ffhq_dev_{seen:05d}.png"
            if seen < dev_size
            else test_dir / f"ffhq_test_{seen - dev_size:05d}.png"
        )
        if not out_path.exists():
            img.save(out_path)
        seen += 1


def prepare_dataset_splits(
    dataset: str,
    data_root: str = "data",
    dev_size: int = 100,
    test_size: int = 1000,
    image_size: int = 512,
    local_dir: Optional[str] = None,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
) -> Tuple[List[Path], List[Path]]:
    """Return strictly disjoint (dev_paths, test_paths) for CelebA-HQ, FFHQ, or a custom folder.

    Supports multi-laptop sharding via start_idx / end_idx on the test split.
    """
    ds_name = dataset.lower().strip()
    ds_dir = Path(data_root) / ds_name
    dev_dir = ds_dir / "dev"
    test_dir = ds_dir / "test"

    if local_dir:
        src_imgs = _list_images(Path(local_dir))
        if len(src_imgs) < dev_size + 1:
            raise ValueError(f"Local folder {local_dir} has only {len(src_imgs)} images (need > {dev_size}).")
        dev_paths = src_imgs[:dev_size]
        test_paths = src_imgs[dev_size : dev_size + test_size]
    else:
        if ds_name == "celebahq":
            _prepare_celebahq(ds_dir, dev_size=dev_size, test_size=test_size, image_size=image_size)
        elif ds_name == "ffhq":
            _prepare_ffhq(ds_dir, dev_size=dev_size, test_size=test_size, image_size=image_size)
        else:
            raise ValueError(f"Unsupported dataset '{dataset}'. Use 'celebahq', 'ffhq', or pass --local_dir.")
        dev_paths = _list_images(dev_dir)[:dev_size]
        test_paths = _list_images(test_dir)[:test_size]

    # Strict leak-free assertion
    dev_names = {p.resolve() for p in dev_paths}
    test_names = {p.resolve() for p in test_paths}
    assert dev_names.isdisjoint(test_names), "Data leakage detected between Dev gallery and Test split!"

    # Save manifest for reproducibility
    ds_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ds_dir / "split_manifest.json"
    if not manifest_path.exists():
        manifest: Dict[str, object] = {
            "dataset": ds_name,
            "dev_count": len(dev_paths),
            "test_count": len(test_paths),
            "dev_sample_first": dev_paths[0].name if dev_paths else None,
            "test_sample_first": test_paths[0].name if test_paths else None,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Apply multi-machine shard slicing on test split only
    sliced_test = test_paths[start_idx:end_idx]
    return dev_paths, sliced_test
