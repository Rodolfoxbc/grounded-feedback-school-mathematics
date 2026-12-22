"""Verify the regenerated Notebook 01 dataset against the historical Windows exports."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "experimental_outputs" / "01_corpus"
HISTORY = ROOT / "reference_results" / "01_corpus"

def sha(b):
    return hashlib.sha256(b).hexdigest()

def windows_bytes(b):
    return b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {(r["scenario"], r["split"]): r for r in csv.DictReader(f)}

def main():
    original, live = rows(HISTORY/"export_manifest.csv"), rows(LIVE/"export_manifest.csv")
    assert len(original) == len(live) == 39 and original.keys() == live.keys()
    for key, row in live.items():
        expected = original[key]
        assert row["cases"] == expected["cases"], key
        rel = row["file"].replace("\\","/")
        assert rel == expected["file"].replace("\\","/"), key
        data = (LIVE/rel).read_bytes()
        assert sha(data) == row["sha256"], f"Local file checksum mismatch: {rel}"
        assert expected["sha256"] in (sha(data), sha(windows_bytes(data))), f"Historical content differs: {rel}"
    membership = (LIVE/"case_membership.csv").read_bytes()
    expected = (ROOT/"provenance/historical_case_membership_sha256.txt").read_text().strip()
    assert expected in (sha(membership), sha(windows_bytes(membership))), "Historical case membership differs"
    print("Verified all 39 partition hashes (allowing only Windows CRLF/LF conversion) and all historical case memberships.")
    print("Live manifest:", sha((LIVE/"export_manifest.csv").read_bytes()))
    print("Historical manifest:", sha((HISTORY/"export_manifest.csv").read_bytes()))
    print("The native manifest may differ because of platform-specific path separators and line endings.")

if __name__ == "__main__":
    main()
