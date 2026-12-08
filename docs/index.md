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

That is the whole workflow: **add, commit, read.** {doc}`quickstart` walks through a
full example; {doc}`guide/performance` has the benchmark results, including where
neurozarr is not the fastest choice.

Inside the store, data is filed by subject → session → datatype → entities, following BIDS naming conventions. That is a choice about the *output*, not a requirement on your *input* — see {doc}`guide/layout`. You do not need BIDS-formatted data to use this; if you happen to have some, there is a reader for it.

```{toctree}
:hidden:
:caption: Getting started

quickstart
installation
guide/ingest
```

```{toctree}
:hidden:
:caption: User guide

guide/read
guide/edit
guide/derivatives
guide/versioning
guide/reliability
guide/performance
guide/cloud
guide/layout
guide/extensions
guide/cli
```

```{toctree}
:hidden:
:caption: Reference

api
changelog
```
