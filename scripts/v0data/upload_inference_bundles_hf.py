#!/usr/bin/env python
"""Upload v0data inference bundles to a Hugging Face model repository.

Each bundle directory under ``--bundles`` is uploaded to a subfolder of the same
name, and ``--card`` becomes the repository README. Files already in a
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="namespace/name, e.g. user/alphagenome-v0data-fold1")
    parser.add_argument("--bundles", type=Path, required=True, help="Directory holding one subdirectory per bundle.")
    parser.add_argument("--card", type=Path, required=True, help="Model card written to README.md at the repository root.")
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
    api.upload_file(repo_id=args.repo_id, path_or_fileobj=str(args.card), path_in_repo="README.md", commit_message="Update model card")

    remote = set(api.list_repo_files(args.repo_id))
    expected = {"README.md", ".gitattributes"} | {f"{b.name}/{f}" for b in bundles for f in bundle_files(b)}
    missing, extra = expected - remote - {".gitattributes"}, remote - expected
    if missing or extra:
        raise SystemExit(f"Repository does not match the bundles: missing {sorted(missing)}, extra {sorted(extra)}")
    if args.revision_tag:
        api.create_tag(args.repo_id, tag=args.revision_tag, exist_ok=False)
    print(f"https://huggingface.co/{args.repo_id}: {len(remote)} files match {len(bundles)} bundles")


if __name__ == "__main__":
    main()
