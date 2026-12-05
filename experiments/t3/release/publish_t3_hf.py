"""Publish one revision of dmbert-317m-culturax (T3) from a worker's export folder (1 Dec 2026, Yeb's go of ~10:00).

  python publish_t3_hf.py --folder ~/hf_release_t3/hf --repo yhavinga/dmbert-317m-culturax --revision main --create
  python publish_t3_hf.py --folder ~/hf_release_t3/hf --repo yhavinga/dmbert-317m-culturax --revision epoch3
  python publish_t3_hf.py --repo yhavinga/dmbert-317m-culturax --finish      # gated auto, then public; checks

--create makes the repo PRIVATE (refused if it exists); a revision other than main is a branch made from main. Every
upload is followed by a check of the revision on the Hub: the same file names, and for every file its size and (LFS
files) sha256 equal to the local file. --finish sets the gate (--gated, default auto), then private = False, and reads both back.
The token is the worker's ~/.cache/huggingface/token; nothing prints it.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(api, repo, revision, folder):
    local = {p.name: p for p in Path(folder).iterdir() if p.is_file()}
    info = api.model_info(repo, revision=revision, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings if s.rfilename != ".gitattributes"}
    out = {"revision": revision, "commit": info.sha, "files": {}, "ok": set(local) == set(remote)}
    if not out["ok"]:
        out["names"] = {"local_only": sorted(set(local) - set(remote)), "hub_only": sorted(set(remote) - set(local))}
    for name, p in sorted(local.items()):
        s = remote.get(name)
        size_ok = s is not None and s.size == p.stat().st_size
        lfs = getattr(s, "lfs", None) if s is not None else None
        sha_ok = None if lfs is None else lfs.sha256 == sha256(p)
        out["files"][name] = {"size": p.stat().st_size, "size_ok": size_ok, "lfs_sha256_ok": sha_ok}
        out["ok"] = out["ok"] and size_ok and sha_ok is not False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--folder")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--create", action="store_true")
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--gated", default="auto", choices=["auto", "manual", "none"],
                    help="--finish: the gate (none: ungated, as for the models on opt-out data)")
    args = ap.parse_args()
    api = HfApi()
    if args.finish:
        gated = False if args.gated == "none" else args.gated
        api.update_repo_settings(args.repo, gated=gated)
        api.update_repo_settings(args.repo, private=False)
        info = api.model_info(args.repo)
        res = {"repo": args.repo, "private": info.private, "gated": info.gated,
               "branches": sorted(b.name for b in api.list_repo_refs(args.repo).branches)}
        print("FINISH " + json.dumps(res), flush=True)
        sys.exit(0 if (res["private"] is False and res["gated"] == gated and "epoch3" in res["branches"]) else 1)
    if args.create:
        if api.repo_exists(args.repo):
            sys.exit(f"{args.repo} exists already")
        api.create_repo(args.repo, private=True)
    if args.revision != "main":
        api.create_branch(args.repo, branch=args.revision, exist_ok=True)
    commit = api.upload_folder(folder_path=args.folder, repo_id=args.repo, revision=args.revision,
                               commit_message=f"{args.repo.split('/')[-1]}, revision {args.revision}")
    res = verify(api, args.repo, args.revision, args.folder)
    res["upload_commit"] = commit.oid
    print("VERIFY " + json.dumps(res), flush=True)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
