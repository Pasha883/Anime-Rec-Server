"""Convert an `akane_v2_serving` `.pt` bundle into a Pure-NumPy + `mmap` bundle.

Output directory layout:
  - `manifest.json`: format metadata, `through` timestamp, seed configs & calibration
  - `backbone.npz`: catalog arrays + float32 Transformer/FamiliarMLP/Gate weights + `item_bias`
  - `ep_table_s0.npy` (+ `ep_table_s1.npy` for 2-seed): raw `.npy` item embeddings (`float16`
    by default) directly loadable via `np.load(..., mmap_mode="r")` with zero `torch` import!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import sys
from time import perf_counter

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "akane_server"

from .catalog_store import CatalogStore, normalize_catalog_from_bundle  # noqa: E402
from .numpy_engine import AkaneNumpyEngine, is_backbone_key  # noqa: E402


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


def export_numpy_bundle(
    src_pt: str | Path,
    out_dir: str | Path,
    *,
    max_seeds: int | None = None,
    ep_dtype: str = "float16",
    compress_backbone: bool = True,
) -> dict:
    """Export `.pt` serving bundle to a Pure-NumPy + `mmap` directory bundle."""
    import torch

    t0 = perf_counter()
    src_path = Path(src_pt)
    dst_dir = Path(out_dir)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source `.pt` bundle not found: {src_path}")
    if ep_dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported ep_dtype {ep_dtype!r}; expected 'float16' or 'float32'")
    np_ep_dtype = np.float16 if ep_dtype == "float16" else np.float32

    pack = torch.load(src_path, map_location="cpu", weights_only=False)
    if not isinstance(pack, dict) or (not pack.get("v2_serving") and "models" not in pack):
        raise ValueError(f"Expected `akane_v2_serving` dict in {src_path}")

    raw_models = list(pack["models"])
    if max_seeds is not None and max_seeds > 0:
        raw_models = raw_models[: int(max_seeds)]
    if not raw_models:
        raise ValueError("Source bundle has zero model seeds.")

    cat = normalize_catalog_from_bundle(pack)

    if dst_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {dst_dir}")
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=dst_dir.parent, prefix=f".{dst_dir.name}."))

    npz_arrays: dict[str, np.ndarray] = {
        "catalog_ids": np.asarray(cat.ids, dtype=np.int64),
        "domains": np.asarray(cat.domain, dtype=np.int64),
        "release_latest": np.asarray(cat.release, dtype=np.int64),
        "frequency": np.asarray(cat.frequency, dtype=np.int64),
        "train_id_array": np.asarray(cat.train_id, dtype=np.int64),
    }

    seeds_manifest: list[dict] = []
    for si, ms in enumerate(raw_models):
        ep_np = np.ascontiguousarray(ms["ep_table"].detach().cpu().numpy(), dtype=np_ep_dtype)
        ep_fname = f"ep_table_s{si}.npy"
        np.save(tmp_dir / ep_fname, ep_np, allow_pickle=False)

        bias_np = np.ascontiguousarray(ms["item_bias"].detach().cpu().numpy(), dtype=np.float32)
        npz_arrays[f"s{si}__item_bias"] = bias_np

        b_state = ms["backbone_state"]
        for k, v in b_state.items():
            if is_backbone_key(k):
                npz_arrays[f"s{si}__state__{k}"] = np.ascontiguousarray(
                    v.detach().cpu().numpy(), dtype=np.float32
                )

        seeds_manifest.append(
            {
                "index": si,
                "config": _json_safe(ms["config"]),
                "calibration": _json_safe(ms.get("calibration") or {}),
                "ep_table_file": ep_fname,
                "ep_table_dtype": ep_dtype,
                "ep_table_shape": list(ep_np.shape),
            }
        )

    bb_path = tmp_dir / "backbone.npz"
    if compress_backbone:
        np.savez_compressed(bb_path, **npz_arrays)
    else:
        np.savez(bb_path, **npz_arrays)

    manifest = {
        "format": "akane_v2_numpy_serving",
        "version": 1,
        "v2_serving": True,
        "through": int(pack["through"]) if pack.get("through") is not None else None,
        "n_seeds": len(seeds_manifest),
        "source_bundle": src_path.name,
        "seeds": seeds_manifest,
    }
    (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tmp_dir.rename(dst_dir)

    files = sorted(dst_dir.iterdir())
    total_bytes = sum(f.stat().st_size for f in files if f.is_file())
    elapsed = perf_counter() - t0
    return {
        "out_dir": str(dst_dir),
        "n_seeds": len(seeds_manifest),
        "ep_dtype": ep_dtype,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "files_mb": {f.name: round(f.stat().st_size / (1024.0 * 1024.0), 2) for f in files if f.is_file()},
        "elapsed_s": round(elapsed, 2),
    }


def verify_parity(
    pt_path: str | Path,
    np_dir: str | Path,
    catalog_cache: str | Path,
    *,
    max_seeds: int | None = None,
) -> dict:
    """Verify log-prob `max_abs_diff < 1e-4` & 100% top-24 parity across all 4 domains and 3 modes."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    from .engine import TorchAkaneEngine

    store = CatalogStore.load(cache_path=catalog_cache, save_cache=False)
    eng_pt = TorchAkaneEngine(pt_path, store, device="cpu", max_seeds=max_seeds, cpu_threads=4)
    eng_np = AkaneNumpyEngine(np_dir, store, max_seeds=max_seeds, use_mmap=True)

    profiles = [
        ["Steins;Gate", "Death Note", "Code Geass", "Re:Zero", "Mushoku Tensei", "Berserk", "Vinland Saga"],
        ["Naruto", "Bleach", "One Piece", "Fate/Zero", "Bakemonogatari", "Monster"],
        ["Your Lie in April", "Toradora!", "Clannad", "Violet Evergarden", "Slam Dunk", "Haikyuu!!"],
    ]

    max_lp_diff = 0.0
    for prof in profiles:
        aids = [int(a) for a in (store.resolve(q) for q in prof) if a is not None]
        for d in (1, 2, 3, 4):
            for dedup, strict in ((False, False), (True, False), (True, True)):
                lp_pt_t, m_pt_t, _ = eng_pt.score_domain_distribution(
                    aids, d, dedup_franchise=dedup, strict=strict
                )
                lp_pt = lp_pt_t.detach().cpu().numpy()
                m_pt = m_pt_t.detach().cpu().numpy()
                lp_np, m_np, _ = eng_np.score_domain_distribution(
                    aids, d, dedup_franchise=dedup, strict=strict
                )
                if not np.array_equal(m_pt, m_np):
                    raise AssertionError(f"Mask mismatch on domain {d} (dedup={dedup}, strict={strict})")
                if m_np.any():
                    diff = float(np.max(np.abs(lp_pt[m_np] - lp_np[m_np])))
                    if diff > max_lp_diff:
                        max_lp_diff = diff

    domain_targets = (["anime"], ["manga"], ["ranobe"], ["oneshot"], ["manga", "oneshot"], None)
    modes = (
        {"dedup_franchise": True, "strict": False, "dp_min_novel": 0},
        {"dedup_franchise": True, "strict": False, "dp_min_novel": 14},
        {"dedup_franchise": True, "strict": True, "dp_min_novel": 0},
    )
    checked_calls = 0
    exact_matches = 0
    for prof in profiles:
        for mts in domain_targets:
            for mode in modes:
                r_pt = eng_pt.recommend(prof, media_types=mts, top_k=24, **mode)
                r_np = eng_np.recommend(prof, media_types=mts, top_k=24, **mode)
                ids_pt = [x["anilist_id"] for x in r_pt["recs"]]
                ids_np = [x["anilist_id"] for x in r_np["recs"]]
                checked_calls += 1
                if ids_pt != ids_np:
                    raise AssertionError(
                        f"Top-24 mismatch for mts={mts}, mode={mode}: pt={ids_pt[:6]} vs np={ids_np[:6]}"
                    )
                exact_matches += 1

    eng_np.close()
    if max_lp_diff >= 1e-4:
        raise AssertionError(f"Expected max_abs_diff < 1e-4, got {max_lp_diff:.3e}")

    return {
        "max_logprob_abs_diff": max_lp_diff,
        "top24_parity_calls": checked_calls,
        "top24_exact_matches": exact_matches,
        "parity_100pct": exact_matches == checked_calls,
    }


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    ap = argparse.ArgumentParser(description="Export AKANE `.pt` serving bundle to Pure-NumPy + mmap format.")
    ap.add_argument("--src", required=True, help="Path to source akane_v2_serving .pt file")
    ap.add_argument("--out", required=True, help="Output directory for NumPy bundle")
    ap.add_argument("--max-seeds", type=int, default=None, help="Optional seed limit (e.g. 1)")
    ap.add_argument("--ep-dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--no-compress", action="store_true", help="Store backbone.npz uncompressed")
    ap.add_argument("--verify", action="store_true", help="Run CPU log-prob & top-24 parity check vs PyTorch")
    ap.add_argument("--catalog-cache", default=None, help="Path to catalog_slim.pkl for --verify")
    args = ap.parse_args(argv)

    summary = export_numpy_bundle(
        args.src,
        args.out,
        max_seeds=args.max_seeds,
        ep_dtype=args.ep_dtype,
        compress_backbone=not args.no_compress,
    )
    print("=== Exported AKANE Pure-NumPy Bundle ===")
    print(json.dumps(summary, indent=2))

    if args.verify:
        prod_dir = Path(__file__).resolve().parents[1]
        cache_path = Path(args.catalog_cache) if args.catalog_cache else (prod_dir / "data" / "catalog_slim.pkl")
        parity = verify_parity(args.src, args.out, cache_path, max_seeds=args.max_seeds)
        print("=== CPU Parity Verification ===")
        print(json.dumps(parity, indent=2))


if __name__ == "__main__":
    main()
