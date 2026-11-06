"""Download the public evaluation datasets that are not already on disk; resumable.

	python scripts/bench/fetch_datasets.py <root> [--only ds000117,dandi000397,...]

Each dataset goes to <root>/<name>/ with a SOURCES.tsv listing every file's origin and
size. A file already present at its full size is skipped, so rerunning finishes a
partial download. Standard library only (it runs anywhere python3 does).
"""
import argparse
import json
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org"
DANDI = "https://api.dandiarchive.org/api"


def openneuro(accession: str, skip: tuple[str, ...]) -> list[tuple[str, str, int]]:
	"""(relative path, url, size) for every file of an OpenNeuro dataset's public S3 copy."""
	ns, out, token = "{http://s3.amazonaws.com/doc/2006-03-01/}", [], None
	while True:
		query = {"list-type": "2", "prefix": f"{accession}/", **({"continuation-token": token} if token else {})}
		root = ET.fromstring(urllib.request.urlopen(f"{S3}?{urllib.parse.urlencode(query)}", timeout=120).read())
		for c in root.iter(ns + "Contents"):
			key, size = c.find(ns + "Key").text, int(c.find(ns + "Size").text)  # type: ignore[union-attr, arg-type]
			rel = key.split("/", 1)[1]
			if rel and not rel.startswith(skip) and not key.endswith("/"):
				out.append((rel, f"{S3}/{urllib.parse.quote(key)}", size))
		if root.find(ns + "IsTruncated").text != "true":  # type: ignore[union-attr]
			return out
		token = root.find(ns + "NextContinuationToken").text  # type: ignore[union-attr]


def dandi(dandiset: str, keep: str = "") -> list[tuple[str, str, int]]:
	"""(relative path, url, size) for a dandiset's draft assets whose path starts with ``keep``."""
	out, url = [], f"{DANDI}/dandisets/{dandiset}/versions/draft/assets/?page_size=200"
	while url:
		page = json.load(urllib.request.urlopen(url, timeout=120))
		out += [(a["path"], f"{DANDI}/assets/{a['asset_id']}/download/", a["size"])
				for a in page["results"] if a["path"].startswith(keep)]
		url = page["next"]
	return out


DATASETS = {  # name -> files; see the evaluation design notes for why each was chosen
	"ds000117": lambda: openneuro("ds000117", skip=("derivatives/", ".datalad/", ".git")),  # MEG + EEG + MRI, 16 subjects
	"dandi000397": lambda: dandi("000397"),  # human Neuropixels, raw 30 kHz traces
	"dandi001771": lambda: dandi("001771"),  # rat Neuropixels units + 36 behaviour videos
	"dandi000623": lambda: dandi("000623", keep="sub-CS62/"),  # one patient: iEEG, single units, eye tracking
}
GIT = {"bids_nirs_tapping": "https://github.com/rob-luke/BIDS-NIRS-Tapping.git"}  # fNIRS, BIDS + SNIRF


def fetch(target: Path, url: str, size: int) -> str:
	if target.exists() and target.stat().st_size == size:
		return "have"
	target.parent.mkdir(parents=True, exist_ok=True)
	partial = target.with_name(target.name + ".part")
	start = partial.stat().st_size if partial.exists() else 0
	request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
	with urllib.request.urlopen(request, timeout=300) as r, open(partial, "ab" if start and r.status == 206 else "wb") as f:
		while chunk := r.read(8 << 20):
			f.write(chunk)
	if partial.stat().st_size != size:
		raise OSError(f"{target}: got {partial.stat().st_size} of {size} bytes")
	partial.rename(target)
	return "got"


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("root", type=Path)
	ap.add_argument("--only", help="comma-separated names (default: all)")
	a = ap.parse_args()
	names = a.only.split(",") if a.only else [*DATASETS, *GIT]
	failed = 0
	for name in names:
		dest = a.root / name
		if name in GIT:
			if not (dest / ".git").exists():
				subprocess.run(["git", "clone", "--depth", "1", GIT[name], str(dest)], check=True)
			rev = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
			(dest / "SOURCES.tsv").write_text(f"source\trevision\n{GIT[name]}\t{rev}\n")
			print(f"{name}: git {rev[:10]}", flush=True)
			continue
		files = DATASETS[name]()
		total = sum(s for _, _, s in files)
		print(f"{name}: {len(files)} files, {total / 1e9:.1f} GB", flush=True)
		with ThreadPoolExecutor(8) as pool:
			results = list(pool.map(lambda f: _try(fetch, dest / f[0], f[1], f[2]), files))
		bad = [(f[0], r) for f, r in zip(files, results) if r not in ("have", "got")]
		failed += len(bad)
		for path, error in bad:
			print(f"   FAILED {path}: {error}", flush=True)
		dest.mkdir(parents=True, exist_ok=True)
		(dest / "SOURCES.tsv").write_text("path\turl\tbytes\n" + "".join(f"{p}\t{u}\t{s}\n" for p, u, s in files))
		print(f"   {sum(r == 'got' for r in results)} downloaded, {sum(r == 'have' for r in results)} already there, "
			  f"{len(bad)} failed", flush=True)
	sys.exit(1 if failed else 0)


def _try(func, *args):  # type: ignore[no-untyped-def]
	try:
		return func(*args)
	except Exception as exc:  # noqa: BLE001  -- reported per file; a rerun resumes it
		return f"{type(exc).__name__}: {exc}"


if __name__ == "__main__":
	main()
