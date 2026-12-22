"""Recover the original inputs from the two published datasets, without new annotations."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
RAW = "ASSISTments_2009_2010.csv"
CORE = ["educator_enrichment_completed.csv"] + [f"feedback_{s}.jsonl" for s in SPLITS]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual}; expected {expected}. Do not silently substitute a different dataset version.")

def unique_file(folder, name):
    matches = list(folder.rglob(name))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name} in {folder}; found {len(matches)}")
    return matches[0]

def recover_interactions(raw_path, out, hashes):
    raw = pd.read_csv(raw_path, encoding="cp1252", low_memory=False)
    raw.columns = raw.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    if raw.shape != (525534, 30):
        raise ValueError(f"Unexpected raw dataset shape: {raw.shape}")
    df = raw.rename(columns={"skill_name": "skill", "attempt_count": "attempts"})
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df.dropna(subset=["user_id", "problem_id", "correct"]).copy()
    df["user_id"] = df["user_id"].astype(str)
    df["problem_id"] = df["problem_id"].astype(str)
    agg = {"correct": "max", "attempts": "max", "hint_count": "max"}
    for col in ("skill", "answer_type"):
        agg[col] = lambda s: " | ".join(sorted(set(map(str, s.dropna()))))
    clean = df.groupby(["user_id", "problem_id"], as_index=False).agg(agg)
    clean["case_id"] = np.arange(len(clean))
    assert len(clean) == 342081
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=42).split(clean, groups=clean.user_id))
    train, temp = clean.iloc[a].copy(), clean.iloc[b].copy()
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=42).split(temp, groups=temp.user_id))
    for split, frame, size, students in zip(SPLITS, (train, temp.iloc[a].copy(), temp.iloc[b].copy()), (243566, 50017, 48498), (2951, 633, 633)):
        assert len(frame) == size and frame.user_id.nunique() == students
        frame["split"] = split
        path = out / f"{split}_interactions.csv"
        frame.to_csv(path, index=False, lineterminator="\r\n")
        check(path, hashes[path.name])
        print("Recovered and verified:", path.name, size)

def recover_full(out, hashes):
    # The historical whole corpus is in canonical CSV order; the partition
    # serialization differs only by the trailing split field.
    df = pd.read_csv(out / CORE[0], keep_default_na=False)
    rows = {}
    for split in SPLITS:
        file = out / f"feedback_{split}.jsonl"
        for line in file.read_bytes().splitlines():
            obj = json.loads(line)
            key = (int(obj["user_id"]), int(obj["problem_id"]))
            if key in rows or obj["split"] != split:
                raise ValueError("Invalid original partition membership")
            suffix = b',"split":"' + split.encode() + b'"}'
            if not line.endswith(suffix):
                raise ValueError("Unexpected JSONL serialization")
            rows[key] = line[:-len(suffix)] + b"}\n"
    keys = list(zip(df.user_id, df.problem_id))
    assert len(keys) == len(rows) == 500 and set(keys) == set(rows)
    path = out / "feedback_corpus.jsonl"
    path.write_bytes(b"".join(rows[k] for k in keys))
    check(path, hashes[path.name])
    summary = ROOT / "provenance" / "feedback_corpus_summary.csv"
    check(summary, hashes[summary.name])
    shutil.copyfile(summary, out / summary.name)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True, help="Exact IEEE DataPort CSV")
    ap.add_argument("--figshare", type=Path, required=True, help="Extracted Figshare item directory, or downloaded ZIP")
    args = ap.parse_args()
    hashes = json.loads((ROOT / "provenance" / "input_hashes.json").read_text())
    check(args.raw, hashes[RAW])
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        folder = args.figshare
        if folder.is_file() and zipfile.is_zipfile(folder):
            with zipfile.ZipFile(folder) as z:
                for member in z.infolist():
                    target = (work / member.filename).resolve()
                    if not target.is_relative_to(work.resolve()):
                        raise ValueError("Unsafe ZIP path")
                z.extractall(work / "figshare")
            folder = work / "figshare"
        if not folder.is_dir():
            raise ValueError("Provide the Figshare download directory or archive")
        staged = work / "outputs"
        staged.mkdir()
        for name in CORE:
            f = unique_file(folder, name)
            check(f, hashes[name])
            shutil.copyfile(f, staged / name)
        recover_interactions(args.raw, staged, hashes)
        recover_full(staged, hashes)
        planned = [(args.raw, ROOT / "data" / RAW)] + [(f, ROOT / "outputs" / f.name) for f in staged.iterdir()]
        # Never overwrite a conflicting local input.
        for src, dst in planned:
            if dst.exists() and sha(dst) != sha(src):
                raise ValueError(f"Conflicting existing input: {dst}. Move it aside before retrying.")
        for src, dst in planned:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copyfile(src, dst)
        print("All 10 historical input hashes matched; ready to execute Notebook 00.")

if __name__ == "__main__":
    main()
