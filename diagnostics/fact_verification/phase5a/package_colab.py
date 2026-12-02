"""Build and validate an allowlisted Configuration A ZIP."""

import argparse
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from diagnostics.fact_verification.phase5a.prepare_review import HERE, PHASE4, PREPARED

SOURCES = {
    "train_colab.py": PHASE4 / "train_colab.py",
    "prepare_dataset.py": PHASE4 / "prepare_dataset.py",
    "training_config.json": PHASE4 / "training_config.json",
    "prepared/train.jsonl": PREPARED / "train.jsonl",
    "prepared/validation.jsonl": PREPARED / "validation.jsonl",
    "prepared/manifest.json": PREPARED / "manifest.json",
    "COLAB.md": HERE / "colab_cells.md",
}
MANIFEST = "package_manifest.json"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def validate_package(path):
    with ZipFile(path) as file:
        names = file.namelist()
        if len(names) != len(SOURCES) + 1 or set(names) != (set(SOURCES) | {MANIFEST}):
            raise ValueError("Archive contains missing, unexpected, or duplicated entries.")
        data = json.loads(file.read(MANIFEST))
        if set(data["files"]) != set(SOURCES) or any(
            digest(file.read(name)) != sha for name, sha in data["files"].items()
        ):
            raise ValueError("Archive integrity check failed.")
        prepared = json.loads(file.read("prepared/manifest.json"))
        for split in ("train", "validation"):
            name = f"{split}.jsonl"
            if prepared["output_sha256"][name] != digest(file.read(f"prepared/{name}")):
                raise ValueError("Packaged dataset does not match the Phase 4 manifest.")
        return data


def build(path):
    payloads = {name: source.read_bytes() for name, source in SOURCES.items()}
    payloads[MANIFEST] = json.dumps({
        "configuration": "A: exploratory weak unrelated neutral baseline",
        "files": {name: digest(content) for name, content in payloads.items()},
    }, indent=2).encode("utf-8")
    with ZipFile(path, "x") as archive:
        for name, contents in payloads.items():
            archive.writestr(ZipInfo(name), contents, compress_type=ZIP_DEFLATED, compresslevel=9)
    validate_package(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "configuration_a_colab.zip"
    if not args.check:
        build(path)
    validate_package(path)
    print(f"{path.name}: {path.stat().st_size} bytes; hashes verified.")


if __name__ == "__main__":
    main()
