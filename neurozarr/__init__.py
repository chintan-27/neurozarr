"""Put neural and behavioral recordings into a versioned Zarr/Icechunk store.

Point :class:`Repo` at a destination, add data, and save::

    from neurozarr import Repo

    repo = Repo.init("./study.zarr")
    visit = repo.create_subject("sub-001").add_visit("ses-1")
    visit.add_recording(raw, task="Rest", run=1)
    repo.commit("first recording")

To fill a store in bulk instead, hand :meth:`Repo.add` a reader:
:class:`ManifestReader` for files described in a table, :class:`BidsReader`
for data already in BIDS form, or one of your own implementing
:class:`Reader`.

Inside the store, data is filed by subject, session, datatype and entities,
following BIDS naming conventions -- a choice about the output, not a
requirement on the input.
"""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

import icechunk

from .entities import Entities
from .diagnostics import Severity, ValidationIssue, ValidationReport
from .errors import (
	NeurozarrError, SchemaVersionError, StoreIntegrityError, UnsupportedFormatError,
	ValidationError, WriteConflictError, MergeConflictError,
)
from .items import Array, Attrs, ExternalFile, Reader, Recording, Table
from .log import set_verbosity
from .read import ArrayView, ExternalFileView, RecordingView, TableView
from .repo import Repo, Subject, Visit
from .storage import StorageFactory, StorageTarget, storage_from
from .writer import CodecConfig, ExistingPolicy, Writer

# Icechunk's own Rust-side warnings (e.g. "LocalFileSystem storage is not safe
# for concurrent commits") print regardless of RUST_LOG, and don't apply to how
# neurozarr uses it -- each subject already gets its own repository, so the
# concurrent-commit case it's warning about doesn't happen here. Silenced once,
# at import time, so using neurozarr never requires knowing icechunk exists.
icechunk.set_logs_filter("error")

# The readers (mne, and matplotlib/scipy under it: ~1 s), validation and export load on
# first use: reading and searching a store needs none of them.
_LAZY = {
	**dict.fromkeys(("BidsReader", "ManifestReader", "UnclaimedPolicy", "available_readers", "open_reader",
					 "reader_for", "register_format", "register_reader", "registered_formats"), "readers"),
	**dict.fromkeys(("inspect_source", "inspect_store", "validate_source"), "validate"),
	**dict.fromkeys(("export_bids", "verify"), "verify"),
	**dict.fromkeys(("subject", "session", "recording", "channel", "event", "window", "segment"), "chain"),
}


def __getattr__(name: str) -> Any:
	if name in _LAZY:
		from importlib import import_module
		value = getattr(import_module(f".{_LAZY[name]}", __name__), name)
		globals()[name] = value
		return value
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
	from .readers import (
		BidsReader, ManifestReader, UnclaimedPolicy, available_readers, open_reader,
		reader_for, register_format, register_reader, registered_formats,
	)
	from .validate import inspect_source, inspect_store, validate_source
	from .verify import export_bids, verify
	from .chain import channel, event, recording, segment, session, subject, window

try:
	__version__ = version("neurozarr")
except PackageNotFoundError:  # running from a source tree that was never installed
	__version__ = "0.0.0.dev0"

__all__ = [
	"__version__",
	"Repo", "Subject", "Visit",
	"Entities", "Attrs", "Recording", "Table", "ExternalFile", "Array", "Reader",
	"BidsReader", "ManifestReader", "available_readers", "open_reader", "reader_for", "register_reader",
	"UnclaimedPolicy", "register_format", "registered_formats",
	"RecordingView", "TableView", "ExternalFileView", "ArrayView",
	"CodecConfig", "ExistingPolicy", "Writer",
	"StorageFactory", "StorageTarget", "storage_from", "set_verbosity",
	"Severity", "ValidationIssue", "ValidationReport", "inspect_source", "inspect_store", "validate_source",
	"NeurozarrError", "ValidationError", "SchemaVersionError", "StoreIntegrityError",
	"WriteConflictError", "MergeConflictError", "UnsupportedFormatError",
	"verify", "export_bids",
	"subject", "session", "recording", "channel", "event", "window", "segment",
]
