#!/usr/bin/env python
"""Upload v0data inference bundles to a Hugging Face model repository.

Each bundle directory under ``--bundles`` is uploaded to a subfolder of the same
name. The repository README is a model card built from the first bundle's
README with Hugging Face license metadata, and that bundle's LICENSE is also
placed at the repository root. Files already in a
subfolder that the local bundle lacks are deleted, so re-uploading a bundle
leaves no orphaned checkpoint blobs. After upload, the repository's file list
is compared with each bundle's ``SHA256SUMS``.

Requires a Hugging Face token with write access (``hf auth login``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def bundle_files(bundle: Path) -> set[str]:
    listed = {line.split(maxsplit=1)[1] for line in (bundle / "SHA256SUMS").read_text().splitlines() if line.strip()}
    return listed | {"SHA256SUMS"}


def model_card(bundles: list[Path], license_name: str) -> str:
    front = f"---\nlicense: other\nlicense_name: {license_name}\nlicense_link: LICENSE\n---\n\n"
    layout = (
        "This repository holds one inference bundle per subfolder ("
        + ", ".join(f"`{b.name}/`" for b in bundles)
        + "). Pass a subfolder to `load_inference_bundle`. The README below is also included in each bundle.\n\n"
    )
    return front + layout + (bundles[0] / "README.md").read_text()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="namespace/name, e.g. user/alphagenome-v0data-fold1")
    parser.add_argument("--bundles", type=Path, required=True, help="Directory holding one subdirectory per bundle.")
    parser.add_argument("--license-name", default="alphagenome-license", help="Hugging Face license_name for license: other.")
    parser.add_argument("--revision-tag", help="Optional tag to create on the uploaded commit, e.g. v1.")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    bundles = sorted(path for path in args.bundles.iterdir() if (path / "SHA256SUMS").exists())
    for bundle in bundles:
        api.upload_folder(
            repo_id=args.repo_id,
            folder_path=bundle,
            path_in_repo=bundle.name,
            delete_patterns="**",
            commit_message=f"Upload {bundle.name} bundle",
        )
    api.upload_file(
        repo_id=args.repo_id,
        path_or_fileobj=model_card(bundles, args.license_name).encode(),
        path_in_repo="README.md",
        commit_message="Update model card",
    )
    api.upload_file(repo_id=args.repo_id, path_or_fileobj=str(bundles[0] / "LICENSE"), path_in_repo="LICENSE", commit_message="Add license")

    remote = set(api.list_repo_files(args.repo_id))
    expected = {"README.md", "LICENSE", ".gitattributes"} | {f"{b.name}/{f}" for b in bundles for f in bundle_files(b)}
    missing, extra = expected - remote - {".gitattributes"}, remote - expected
    if missing or extra:
        raise SystemExit(f"Repository does not match the bundles: missing {sorted(missing)}, extra {sorted(extra)}")
    if args.revision_tag:
        api.create_tag(args.repo_id, tag=args.revision_tag, exist_ok=False)
    print(f"https://huggingface.co/{args.repo_id}: {len(remote)} files match {len(bundles)} bundles")


if __name__ == "__main__":
    main()
