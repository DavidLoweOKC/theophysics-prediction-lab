#!/usr/bin/env python3
"""
Create a prediction bundle plus cryptographic hashes for later public timestamping.

Goal:
- Freeze the exact prediction content before outcome review.
- Hash the bundle and referenced artifacts.
- Produce a manifest that can be pushed to public timestamp systems.

This script does not itself guarantee truth.
It guarantees a cleaner chain-of-custody.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def git_commit_for(path: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def tool_exists(cmd: str) -> bool:
    try:
        subprocess.check_output(["where", cmd], stderr=subprocess.DEVNULL, text=True)
        return True
    except Exception:
        return False


def build_manifest(
    bundle_path: Path,
    artifact_paths: List[Path],
    label: str,
    description: str,
    repo_root: Optional[Path],
) -> Dict[str, object]:
    bundle_text = bundle_path.read_text(encoding="utf-8")
    bundle_hash = sha256_text(bundle_text)

    artifacts = []
    for artifact in artifact_paths:
        artifacts.append(
            {
                "path": str(artifact),
                "sha256": sha256_file(artifact),
                "bytes": artifact.stat().st_size,
            }
        )

    repo_commit = git_commit_for(repo_root) if repo_root else None

    return {
        "schema_version": "1.0",
        "created_at_utc": utc_now(),
        "label": label,
        "description": description,
        "prediction_bundle": {
            "path": str(bundle_path),
            "sha256": bundle_hash,
            "bytes": bundle_path.stat().st_size,
        },
        "artifacts": artifacts,
        "repository": {
            "root": str(repo_root) if repo_root else None,
            "git_commit": repo_commit,
        },
        "recommended_public_timestamp_layers": {
            "opentimestamps": "Create a .ots proof for the manifest or bundle hash.",
            "sigstore_rekor": "Log the manifest hash/signature to Rekor if you want append-only transparency.",
            "github_release_or_pages": "Publish the manifest itself in a public repo or release so humans can retrieve it.",
        },
        "local_environment": {
            "ots_available": tool_exists("ots"),
            "rekor_cli_available": tool_exists("rekor-cli"),
            "gh_available": tool_exists("gh"),
        },
    }


def write_outputs(output_dir: Path, stem: str, manifest: Dict[str, object]) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}.manifest.json"
    sha_path = output_dir / f"{stem}.manifest.sha256"
    readme_path = output_dir / f"{stem}.next-steps.txt"

    manifest_text = json.dumps(manifest, indent=2)
    manifest_hash = sha256_text(manifest_text)

    json_path.write_text(manifest_text, encoding="utf-8")
    sha_path.write_text(f"{manifest_hash}  {json_path.name}\n", encoding="utf-8")

    bundle_hash = manifest["prediction_bundle"]["sha256"]
    next_steps = [
        "Prediction bundle notarization created.",
        "",
        f"Manifest JSON: {json_path}",
        f"Manifest SHA256: {manifest_hash}",
        f"Prediction bundle SHA256: {bundle_hash}",
        "",
        "Recommended next public steps:",
        "1. Commit the bundle + manifest to a public Git repository.",
        "2. Timestamp the manifest or bundle with OpenTimestamps:",
        f"   ots stamp \"{json_path}\"",
        "3. Optionally sign/log the manifest with Sigstore Rekor.",
        "4. Publish the manifest hash in a second place (GitHub Release, Pages, or Zenodo).",
        "",
        "Why this matters:",
        "- The file content is fixed by SHA256.",
        "- The public timestamp proves the file existed before later results.",
        "- A second public mirror makes later deletion harder to hide.",
    ]
    readme_path.write_text("\n".join(next_steps), encoding="utf-8")

    return {
        "manifest_json": json_path,
        "manifest_sha256": sha_path,
        "instructions": readme_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze a prediction bundle with hashes for later public timestamping.")
    parser.add_argument("--bundle", required=True, help="Path to the prediction bundle JSON or markdown.")
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="Additional artifact path to hash. Repeatable.",
    )
    parser.add_argument("--label", default="Prediction Bundle", help="Short label for the bundle.")
    parser.add_argument("--description", default="Predictions frozen before outcome review.", help="Longer manifest description.")
    parser.add_argument("--repo-root", default=None, help="Optional repo root for git commit capture.")
    parser.add_argument("--output-dir", default="reports", help="Where to write manifest outputs.")
    args = parser.parse_args()

    bundle_path = Path(args.bundle).resolve()
    artifact_paths = [Path(p).resolve() for p in args.artifact]
    repo_root = Path(args.repo_root).resolve() if args.repo_root else None

    if not bundle_path.exists():
        raise SystemExit(f"Bundle not found: {bundle_path}")
    for artifact in artifact_paths:
        if not artifact.exists():
            raise SystemExit(f"Artifact not found: {artifact}")

    manifest = build_manifest(
        bundle_path=bundle_path,
        artifact_paths=artifact_paths,
        label=args.label,
        description=args.description,
        repo_root=repo_root,
    )

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parent / output_dir

    stem = f"prediction_bundle_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    outputs = write_outputs(output_dir, stem, manifest)

    print("Created notarization bundle:")
    for label, path in outputs.items():
        print(f"- {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
