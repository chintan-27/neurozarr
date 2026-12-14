# Speed and size

## Converting in parallel

Pass `workers` to {meth}`~neurozarr.Repo.add` to convert with that many processes:

```python
from neurozarr import Repo

if __name__ == "__main__":      # required: workers are started with spawn
    repo = Repo.init("./study.zarr")
    repo.add("./BIDS", workers=6)
    repo.commit("convert")
```

**Workers encode, the parent writes.** Work is split into recordings (a recording with
its sidecars, for a BIDS folder) or else into subjects. Each worker reads its piece and
compresses it in memory; the parent then writes the encoded bytes into the store, which
costs about 5% of a serial conversion. Dataset, subject and session metadata are written
first, by the parent, so workers never write the same thing twice. If anything fails,
nothing is committed. A reader without `units()` or `subjects()`, or an in-memory
store, converts serially.

Reading signal files and compressing them are both CPU-bound, which is why this uses
processes rather than threads. Recordings are opened without preloading and written
one chunk at a time, so peak memory is set by {class}`~neurozarr.CodecConfig`, not by
the largest recording.

The explicit API (`visit.add_recording(...)`) stays serial on purpose: it is for adding
things by hand. For custom logic at scale, put it in a reader and pass that to
`add(..., workers=N)`.

## Choosing codecs

A reader decides how its data is compressed before anything is written: it probes
a few real files (one chunk each, spread across subjects), picks the shuffle mode
that stores each group of data smallest, and every writer applies that plan. It is
recorded in the dataset metadata as `codec_plan`, with the bytes measured.

```python
BidsReader("./BIDS", optimize="balanced", probe_level=2, probe_files=8)  # the defaults
```

| `optimize` | Codec | Use when |
|---|---|---|
| `speed` | Blosc lz4 | write and read speed matter most |
| `balanced` | Blosc zstd level 5 | default |
| `size` | Blosc zstd level 9 | storage cost matters most; writes are much slower |

`probe_level` sets how finely data is grouped — one codec decision per: `0`
nothing (zarr's default, no probing), `1` item type (Recording, Table, Array,
File), `2` item type × stored dtype (default), `3` item type × stored dtype ×
chunk shape, `4` each array, probed as it is written. Levels 1–3 fall back to the
next coarser level for a group the sample didn't see. On five real datasets level
2 came within 0.1–2.3% of probing every recording, and each dataset had only ~5
groups.

The explicit API (`visit.add_recording(...)`) doesn't probe: it uses
`CodecConfig(compressors=...)` if set, else zarr's default. Setting
`compressors` also overrides a reader's plan during `ingest`, with a warning.

## Controlling how data is packed

{class}`~neurozarr.CodecConfig` trades size, fidelity, and windowed-read cost
against each other. Pass one to {meth}`~neurozarr.Repo.init`:

```python
from neurozarr import Repo, CodecConfig

repo = Repo.init("./study.zarr", codec=CodecConfig(
    bitround_k=4,                        # drop 4 low bits before compressing -- lossy, smaller
    chunk_target_bytes=2 * 1024 * 1024,  # smaller chunks: cheaper short windowed reads
    max_chunk_samples=20_000,
))
```

`dtype="int16"` (the default) stores integers with a per-channel scale and
offset, which is lossless for data that arrived as integers, as EDF does, and
compresses best; `bitround_k` only applies there. `dtype="float16"` stores
physical values rounded to half precision instead — use one or the other, not
both. A recording whose source carries no calibration, or stores samples wider
than 16 bits (BDF, most GDF), is always stored as float32, regardless of `dtype`. `chunk_target_bytes` and `max_chunk_samples`
together bound chunk size: larger chunks compress a little better and make
full reads faster, smaller ones make short windowed reads cheaper — see
{doc}`read` for what a windowed read actually fetches.

## Re-running a conversion

Existing paths fail by default. When new data has arrived and you only want to
add it, choose the skip policy:

```python
repo.add(reader, existing="skip")
```

This checks each incoming item against what the store already holds and writes
only the ones that are missing. The saving is roughly proportional to how much
of the dataset is unchanged, so it pays off most when a large store gains a
small amount of new data.

When you specifically want to overwrite what's there instead — reprocessing
with different settings, say — use `existing="replace"` in place of `"skip"`;
{meth}`~neurozarr.Visit.add_recording` and the other `add_*` methods take the
same argument for one item at a time.

On the command line both are flags:

```bash
neurozarr add ./BIDS -j 6 --existing skip && neurozarr commit -m "new sessions"
```

## How reads are made fast

A read never goes through Icechunk if it doesn't have to. Icechunk writes every version,
and only Icechunk writes; but the files it writes (a list of branches, one snapshot file
per version, manifests of chunk locations, and the chunks) follow a published format, so
neurozarr reads them directly:

- **Local disk.** Opening a store reads the branch and the snapshot file; a read looks up
  only the chunk locations it needs and reads those chunks as plain files. Through
  Icechunk, one recording's chunks took 105 ms from the OS cache; read directly, 21 ms.
- **S3.** With `pip install "neurozarr[s3]"` (obstore), a cold read of one window needs 5
  requests instead of Icechunk's 12, and the chunks of a longer read are fetched
  concurrently.

Snapshots and manifests never change once written, so each is read once per process.
Anything the direct reader does not recognise (another format version, virtual chunks,
other cloud storage, an S3 option it can't map) falls back to Icechunk: slower, never
wrong. Writes always go through Icechunk, so commits, branches and crash safety are
Icechunk's.

## Benchmark results

Measured for the accompanying paper on three public datasets (CHB-MIT scalp EEG, 685
recordings; HBN-EEG, 1,342 recordings of 129 channels; DANDI 000397, six 384-channel
Neuropixels recordings), against HDF5, NWB, TileDB, BIDS files and virtual Zarr
references, each tuned within the same budget and used as its users would:

- **Reads and searches:** faster than the fastest other format in 25 of 30 comparisons
  (local disk and S3); per comparison, a median of 3.2× faster (IQR 1.7–4.4×).
- **Finding every recording of a subject or task:** 2–5 ms, against 31 ms–1.7 s for the
  fastest other format.
- **A one-channel, one-second correction:** 1.5–16 MB stored, against 0.5–10 GB when the
  edited files are versioned whole.
- **Going back to an earlier version:** at most 73 ms.

**Where it loses.** All five losses are on the probe dataset:

- One channel of a 384-channel recording reads 2.8× faster from local disk and 2.1× faster
  over S3 from the NWB files through virtual references, because neurozarr stores 64
  channels per chunk (the same blocks that make whole-recording and long reads fast).
- Over S3, a search over this three-file dataset is faster by listing the files (13 against
  26 ms).
- A whole probe recording read 1.2× faster from TileDB on local disk and 1.06× faster over
  S3. Both are within the spread of whole reads on a shared machine (below), so these two
  are not settled either way.

A cold 1 s window costs up to 1.7× what unversioned Zarr with the same layout does (at
most 5 ms more).

**Whole reads of very large recordings on shared machines.** Reading a whole probe
recording builds a 50–100 GB array, and on a busy Linux node the same read took anywhere
from 11 to 42 s. The cause is the kernel, not the format: when free memory is fragmented,
the kernel pauses the program to assemble 2 MB pages, and the pauses grow with what other
jobs are doing. A plain NumPy array of the same size swung the same way (6 to 29 s), and
the program's own CPU time stayed constant. If you read whole recordings of this size,
read them in blocks (`rec.data(start=, stop=)`, see [Reading](read.md)) where you can, or ask your
administrators about transparent huge page defragmentation (`defer` instead of
`madvise`).

Choose `optimize="speed"` when conversion and read time matter most, and
`optimize="size"` when storage does: it made stores within 1% of the smallest format on
EEG and 5% smaller on the probe recordings, at up to 9× the conversion time.
