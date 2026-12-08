# Installation

```bash
pip install "neurozarr @ git+https://github.com/chintan-27/neurozarr"
pip install -e .                      # from a checkout
```

Requires Python 3.12 or newer. Pulls in `icechunk`, `zarr`, `mne`, `pandas` and `numpy`.

## Optional extras

Add them in brackets, e.g. `pip install "neurozarr[s3,formats] @ git+https://github.com/chintan-27/neurozarr"`.

| Extra | Adds | For |
|---|---|---|
| `s3` | `obstore` | fast reads from S3, straight from the store's files (see {doc}`guide/performance`) |
| `formats` | `nibabel`, `neo`, `pydicom`, `tifffile`, `imagecodecs`, `defusedxml`, `antio`, `pymef`, `curryreader`, `pymatreader`, `mffpy`, `hdf5plugin` | every file format past what `mne` reads: NIfTI, spike and intracellular systems, DICOM, TIFF/OME-TIFF, EGI MFF, ANT, MEF3, Curry, FieldTrip, compressed NWB |
| `imaging` | `nibabel` | NIfTI only |
| `docs` | `sphinx`, `myst-parser`, `furo` | building these pages |
| `dev` | test and type-checking tools, and every optional reader | working on neurozarr |

Each optional reader is imported only when its format turns up; without it, that file
is recorded as a reference rather than failing the conversion.

## Type checking

The package ships a `py.typed` marker, so mypy, Pyright and other type checkers
use its annotations rather than treating everything as `Any`. No stub package is
needed.

Values that may be absent are typed as optional, which means a checker catches
their misuse rather than leaving it to fail at runtime. A recording stored
without a sampling frequency, for instance, has `sfreq` and `duration` of
`None`:

```python
rec.duration / 2        # error: unsupported operand types for / ("None" and "int")

if rec.duration is not None:
    rec.duration / 2    # fine
```
