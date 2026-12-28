"""Verify OASIS-1 extraction or unpack authorized longitudinal sources on the VM."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
import zlib


def install(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            shutil.copyfileobj(src, f)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(dest)


def extract_jpegs(archive, root):
    """Reject ambiguous file names, verify CRCs, and repair interrupted extractions."""
    seen = set()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid archive path")
            if path.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            if path in seen:
                raise ValueError("Duplicate image in archive")
            seen.add(path)
            dest = root / path
            if dest.is_file() and dest.stat().st_size == info.file_size and zlib.crc32(dest.read_bytes()) == info.CRC:
                continue
            with z.open(info) as src:
                install(src, dest)
    actual = {p.relative_to(root) for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    if not seen or actual != seen:
        raise ValueError("Unexpected image inventory. Use a fresh data directory.")


def scan_path(name):
    """Whitelist exactly the raw mpr-1 pairs used for overlap checking."""
    path = PurePosixPath(name.removesuffix(".gz"))
    if re.fullmatch(r"OAS1_\d{4}_MR1_mpr-1_anon\.(img|hdr)", path.name):
        return Path("data/oasis1_raw/scans") / path.name
    if re.fullmatch(r"mpr-1\.nifti\.(img|hdr)", path.name) and path.parent.name == "RAW":
        visit = path.parent.parent.name
        if re.fullmatch(r"OAS2_\d{4}_MR\d+", visit):
            return Path("data/oasis2/scans") / visit / "RAW" / path.name
    return None


def extract_scans(archive, seen):
    def write(name, stream):
        dest = scan_path(name)
        if dest is None:
            return
        if dest in seen:
            raise ValueError("Duplicate raw scan component")
        seen.add(dest)
        with stream() as f:
            if name.endswith(".gz"):
                with gzip.GzipFile(fileobj=f) as raw:
                    install(raw, dest)
            else:
                install(f, dest)

    count = len(seen)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                write(info.filename, lambda: z.open(info))
    else:
        with tarfile.open(archive, "r|*") as tar:
            for info in tar:
                if info.isfile():
                    write(info.name, lambda: tar.extractfile(info))
    if len(seen) == count:
        raise ValueError("No raw scans found in source archive")


def followup(manifest):
    seen = set()
    with tempfile.TemporaryDirectory() as temp:
        for row in json.loads(manifest.read_text()):
            if not row["url"].startswith("https://") or row["kind"] not in ("table", "scans"):
                raise ValueError("Expected HTTPS table or scans source")
            path = Path(temp) / "source"
            # Pass signed URLs on stdin so they never appear in process arguments.
            url = row["url"]
            if any(c in url for c in '\n\r"\\'):
                raise ValueError("Invalid source URL")
            subprocess.run(["curl", "--proto", "=https", "-fsSL", "--retry", "3", "-o", str(path), "-K", "-"],
                           input=f'url = "{url}"\n', text=True, check=True)
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("Longitudinal source checksum mismatch")
            if row["kind"] == "table":
                with path.open("rb") as f:
                    install(f, Path("data/oasis2/oasis_longitudinal_demographics.xlsx"))
            else:
                extract_scans(path, seen)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", type=Path)
    args = parser.parse_args()
    if args.followup:
        followup(args.followup)
    else:
        extract_jpegs(Path("data/oasis/imagesoasis.zip"), Path("data/oasis/images"))
