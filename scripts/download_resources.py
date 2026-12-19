"""Download every external resource the project needs (spec §2.4).

Course topic: Practical tools — NLTK corpora, spaCy models and Hugging Face
datasets/models (supporting script, no NLP technique).

Steps (each can be selected with ``--only`` or skipped with ``--skip``):
  nltk     NLTK packages from ``resources.nltk_packages``. NLTK 3.9 renamed
           some packages (punkt -> punkt_tab, ...); a name the installed
           version does not know is logged and ignored.
  spacy    ``python -m spacy download en_core_web_sm`` (skipped if it loads).
  dataset  The Bitext dataset, cached to ``data/raw/bitext.csv``.
  models   Hugging Face model snapshots into the HF cache. Ids come from the
           config keys listed in ``resources.hf_models_cpu`` / ``_gpu``. If an
           id has moved, the Hub's redirect target (or an alias from
           ``resources.hf_model_aliases``) is used. The final ids are written
           to ``models/MANIFEST.json`` under ``"resources"``.

Only weights in one format are fetched (safetensors, else pytorch_model.bin);
ONNX / OpenVINO / TF / Flax exports are skipped to save disk space.

Usage:
    python scripts/download_resources.py                 # everything (cpu + gpu models)
    python scripts/download_resources.py --profile cpu   # only the light CPU models
    python scripts/download_resources.py --only nltk spacy dataset
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot.config import get_path, load_config  # noqa: E402
from chatbot.utils.io import read_json, write_json  # noqa: E402
from chatbot.utils.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("download_resources")

STEPS = ("nltk", "spacy", "dataset", "models")
# Files that are never needed by transformers / sentence-transformers in PyTorch.
IGNORE_PATTERNS = [
    "onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "tf_model*",
    "flax_model*", "rust_model*", "*.tflite", "coreml/*", "*.mlmodel*",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def lookup(cfg: dict[str, Any], dotted: str) -> Any:
    """Value of ``cfg`` at a dotted key such as ``"gpu.reader.model"``."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Config key not found: {dotted}")
        node = node[part]
    return node


# --- NLTK ------------------------------------------------------------------------------

def download_nltk(packages: list[str], download_dir: str | Path | None = None) -> dict[str, str]:
    """Download each package into ``download_dir`` (``paths.nltk_data``); unknown names are tolerated."""
    import nltk

    from chatbot.config import get_path, register_nltk_data

    target = Path(download_dir) if download_dir is not None else get_path("nltk_data")
    target.mkdir(parents=True, exist_ok=True)
    register_nltk_data()
    status: dict[str, str] = {}
    for pkg in packages:
        try:
            ok = nltk.download(pkg, download_dir=str(target), quiet=True, raise_on_error=True)
            status[pkg] = "ok" if ok else "failed"
        except ValueError as exc:  # "not found" in the NLTK index
            status[pkg] = "not_found"
            logger.warning("NLTK package %r not found in this NLTK version (%s) - ignored", pkg, exc)
        except Exception as exc:  # network errors etc.
            status[pkg] = f"error: {exc}"
            logger.error("NLTK package %r failed: %s", pkg, exc)
        print(f"  nltk {pkg:32s} {status[pkg]}")
    return status


# --- spaCy -----------------------------------------------------------------------------

def download_spacy(model: str) -> str:
    """Install the spaCy model package unless it already loads."""
    import spacy

    try:
        spacy.load(model)
        print(f"  spacy {model}: already installed")
        return "ok"
    except OSError:
        pass
    print(f"  spacy {model}: downloading ...")
    proc = subprocess.run([sys.executable, "-m", "spacy", "download", model], capture_output=True, text=True)
    if proc.returncode != 0:
        logger.error("spaCy download failed: %s", proc.stderr[-2000:])
        print(f"  spacy {model}: FAILED (see logs/chatbot.log)")
        return "failed"
    print(f"  spacy {model}: ok")
    return "ok"


# --- Bitext dataset --------------------------------------------------------------------

def download_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load Bitext from the Hub and cache it as CSV (reuses ``prepare_data`` loader)."""
    from chatbot.data_prep.bitext import load_bitext

    df, source = load_bitext(cfg, refresh=True)
    print(f"  dataset {cfg['dataset']['hf_name']}: {len(df)} rows ({source})")
    return {"id": cfg["dataset"]["hf_name"], "rows": int(len(df)), "source": source}


# --- Hugging Face models ---------------------------------------------------------------

def model_ids(cfg: dict[str, Any], profile: str) -> dict[str, str]:
    """Map resource name -> model id for the requested profile ("cpu", "gpu" or "all")."""
    res = cfg["resources"]
    groups = {"cpu": ["hf_models_cpu"], "gpu": ["hf_models_gpu"], "all": ["hf_models_cpu", "hf_models_gpu"]}[profile]
    out: dict[str, str] = {}
    for group in groups:
        for name, key in res[group].items():
            out[name] = str(lookup(cfg, key))
    return out


def resolve_model_id(api: Any, model_id: str, aliases: dict[str, list[str]]) -> tuple[str, Any]:
    """Return (final id, ModelInfo), following Hub redirects and then configured aliases."""
    from huggingface_hub.utils import RepositoryNotFoundError

    for candidate in [model_id, *aliases.get(model_id, [])]:
        try:
            info = api.model_info(candidate, files_metadata=False)
            return info.id, info
        except RepositoryNotFoundError:
            logger.warning("Model id %s not found on the Hub", candidate)
    raise RuntimeError(f"No reachable id for {model_id} (aliases: {aliases.get(model_id, [])})")


def weight_patterns(filenames: list[str]) -> list[str]:
    """Ignore patterns that keep a single weight format (safetensors preferred)."""
    has_safetensors = any(f.endswith(".safetensors") for f in filenames)
    return IGNORE_PATTERNS + (["*.bin", "*.pt", "*.pth"] if has_safetensors else [])


def download_models(cfg: dict[str, Any], profile: str) -> dict[str, dict[str, Any]]:
    """Snapshot every model into the HF cache; return manifest entries."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    aliases: dict[str, list[str]] = cfg["resources"].get("hf_model_aliases", {})
    results: dict[str, dict[str, Any]] = {}
    for name, requested in model_ids(cfg, profile).items():
        entry: dict[str, Any] = {"requested": requested}
        try:
            final_id, info = resolve_model_id(api, requested, aliases)
            files = [s.rfilename for s in (info.siblings or [])]
            local = snapshot_download(final_id, ignore_patterns=weight_patterns(files))
            entry.update(resolved=final_id, revision=info.sha, local_path=local, status="ok",
                         downloaded_at=_now())
            if final_id != requested:
                logger.warning("Model %s resolved to %s - recorded in MANIFEST.json", requested, final_id)
            print(f"  model {name:16s} {final_id}  ok")
        except Exception as exc:
            entry.update(status=f"error: {exc}")
            logger.error("Model %s (%s) failed: %s", name, requested, exc)
            print(f"  model {name:16s} {requested}  FAILED: {exc}")
        results[name] = entry
    return results


# --- manifest --------------------------------------------------------------------------

def update_manifest(section: str, value: Any) -> Path:
    """Merge ``value`` into ``models/MANIFEST.json["resources"][section]``."""
    path = get_path("models") / "MANIFEST.json"
    manifest: dict[str, Any] = read_json(path) if path.exists() else {}
    resources = manifest.setdefault("resources", {})
    if isinstance(value, dict) and isinstance(resources.get(section), dict):
        resources[section].update(value)
    else:
        resources[section] = value
    manifest["updated_at"] = _now()
    return write_json(path, manifest)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=STEPS, help="run only these steps")
    p.add_argument("--skip", nargs="+", choices=STEPS, default=[], help="skip these steps")
    p.add_argument("--profile", choices=["cpu", "gpu", "all"], default="all",
                   help="which Hugging Face models to download (default: all)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    cfg = load_config()
    steps = [s for s in (args.only or STEPS) if s not in args.skip]
    failures = 0

    if "nltk" in steps:
        print("[1/4] NLTK packages")
        status = download_nltk(list(cfg["resources"]["nltk_packages"]))
        update_manifest("nltk", status)
        failures += sum(v.startswith("error") or v == "failed" for v in status.values())
    if "spacy" in steps:
        print("[2/4] spaCy model")
        status = download_spacy(cfg["resources"]["spacy_model"])
        update_manifest("spacy", {cfg["resources"]["spacy_model"]: status})
        failures += status != "ok"
    if "dataset" in steps:
        print("[3/4] Bitext dataset")
        try:
            update_manifest("hf_dataset", download_dataset(cfg))
        except Exception as exc:
            logger.error("Dataset download failed: %s", exc)
            print(f"  dataset FAILED: {exc}")
            failures += 1
    if "models" in steps:
        print(f"[4/4] Hugging Face models (profile {args.profile})")
        results = download_models(cfg, args.profile)
        update_manifest("hf_models", results)
        failures += sum(r["status"] != "ok" for r in results.values())

    print("Done." if failures == 0 else f"Done with {failures} failure(s); see logs/chatbot.log.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
