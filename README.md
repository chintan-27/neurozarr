# neurozarr

Put a folder of neural recordings (EEG, iEEG, MEG, probes, behaviour) into one store
that keeps every version, searches in milliseconds, and reads any slice without reading
the rest, on your laptop or in an S3 bucket.

```python
from neurozarr import Repo

repo = Repo.init("./study.zarr")
repo.add("./my_dataset")                 # a BIDS folder, a table of files, or any folders
repo.commit("first import")

rec = repo.get("sub-01/ses-1/eeg/task-rest_run-1")
values, meta = rec.data(tmin=10, tmax=20)   # ten seconds, nothing else read
```

That is the whole workflow: **add, commit, read.** Everything else is optional.

## Why use it

Measured on three public datasets (CHB-MIT, HBN-EEG, DANDI 000397) against HDF5, NWB,
TileDB, BIDS files and virtual Zarr references, each set up the way its users would:

- **Fast reads.** For each read and search, neurozarr against the *fastest* other format:
  a median of 3.2× faster (interquartile range 1.7–4.4×; 30 comparisons, local disk and
  S3). It was faster in all 20 comparisons on the two EEG datasets.
- **Fast search.** Finding every recording of a subject or task takes 2–5 ms, from an
  index kept with each version; per-second statistics find *when* a channel was loud
  without reading samples.
- **Cheap corrections, real versions.** Fixing one second of one channel stores
  1.5–16 MB, against 0.5–10 GB when the edited files are versioned whole; going back
  to any earlier version takes under 0.1 s.
- **Saves are all or nothing.** A save killed at any moment leaves the old version
  readable, never half of the new one.
- **Exact values.** What you read back matches the source to the last bit (checked
  against independently parsed EDF, NWB and EEGLAB files).

Where it is *not* the best choice: reading one channel of a 384-channel probe recording
is 2–3× faster from the original NWB files through virtual references, because
neurozarr stores 64 channels per chunk. A cold read of a 1 s window costs up to 1.7× what
unversioned Zarr does (at most 5 ms more). Details, and all five comparisons it lost, in
the [performance guide](docs/guide/performance.md#benchmark-results).

## Install

```bash
pip install "neurozarr @ git+https://github.com/chintan-27/neurozarr"
pip install "neurozarr[s3] @ git+https://github.com/chintan-27/neurozarr"       # fast reads from S3
pip install "neurozarr[formats] @ git+https://github.com/chintan-27/neurozarr"  # every file format
```

Python 3.12 or newer.

## A five-minute tour

```python
from neurozarr import Repo, recording, channel, segment
from neurozarr.units import uV

if __name__ == "__main__":                        # needed when workers > 1
    repo = Repo.init("./study.zarr")
    repo.add("./my_dataset", workers=8)           # one process per piece of work
    repo.commit("first import")
    repo.tag("v1")
```

**Find** recordings, channels or moments, from the index, without opening a recording:

```python
repo = Repo.open("./study.zarr")
rest = repo.select.recordings(recording.task == "rest")
len(rest); rest.df                                   # what matched, as a table
loud = repo.select.channels(channel.name == "Cz").segments(segment.data.rms > 200 * uV).spans()
```

**Read** only what you need, as numpy or as an `mne.io.Raw`:

```python
for rec in rest:
    values, meta = rec.data(tmin=10, tmax=20, picks=["Cz", "Pz"])
    raw = rec.raw()                                  # for mne
```

**Correct, save, and go back:**

```python
repo = Repo.open("./study.zarr", mode="a")
rec = repo.get("sub-01/ses-1/eeg/task-rest_run-1")
rec.write(fixed_values, start=5000, picks=["Cz"])   # only the touched chunks are rewritten;
                                                    # a value the stored int16 can't hold is refused, not rounded
repo.commit("fix a bad second on Cz")

repo.diff("v1")                                      # what changed since v1
repo.get("sub-01/ses-1/eeg/task-rest_run-1", version="v1").data()   # the data as it was
```

**In the cloud:** use `s3://bucket/study` instead of a path (also `gs://`, `az://`).

## Command line

The same steps, the way git works:

```bash
neurozarr init ./study.zarr && cd study.zarr
neurozarr add ~/data/my_dataset -j 8     # stage
neurozarr commit -m "first import"      # save a version
neurozarr tag v1
neurozarr find task=rest                # list matching recordings
neurozarr diff v1                       # what changed since v1
neurozarr log --oneline
```

## What goes in

`repo.add` takes a BIDS folder, a CSV with one row per file, or plain folders. Files are
read through `mne` (EDF, BDF, BrainVision, EEGLAB, FIF, CTF, MFF and most other EEG/MEG
formats), `neo` (Intan, SpikeGLX, Open Ephys, Neuralynx and others), NWB, and pandas for
tables; images, video and PDFs are kept byte for byte. Your own format needs a small
reader class. See [Getting data in](docs/guide/ingest.md).

## Documentation

- [Quickstart](docs/quickstart.md): a full worked example
- [Getting data in](docs/guide/ingest.md): BIDS, tables of files, your own reader
- [Reading and searching](docs/guide/read.md)
- [Versions](docs/guide/versioning.md): commit, tag, diff, branch, revert, merge
- [Cloud storage](docs/guide/cloud.md)
- [Speed and size](docs/guide/performance.md): settings, and how reads are made fast
- [Command line](docs/guide/cli.md)
- [How the store is laid out](docs/guide/layout.md)

Build them locally with `pip install -e ".[docs]" && sphinx-build -b html docs docs/_build`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md); release notes are in [CHANGELOG.md](CHANGELOG.md).

## About

This project was built in collaboration with [Claude Code](https://claude.com/claude-code) — pairing on architecture and implementation throughout, with Claude handling a lot of the documentation and routine work, credited as co-author on those commits.

## License

[MIT](LICENSE).
