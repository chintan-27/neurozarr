"""Selection by level, chained: subjects -> sessions -> recordings -> channels / events.

::

	from neurozarr import subject, recording, channel
	from neurozarr.units import uV

	(repo.select.subjects(subject.age < 12)
		.recordings(recording.task == "rest")
		.channels(channel.status == "bad", channel.data.rms > 80 * uV))

Each step keeps a set of things at one level. Going down keeps the children of what was
kept; going up keeps the parents with at least one kept child; the same level twice
keeps what meets both. Conditions are Python expressions on fields named by their
level (``subject.age``), combined with ``&`` ``|`` ``~``; several in one step must all
hold. A field answers to its name in the source files (``subject.Age``) and to its
standard (BIDS) name (``subject.age``); what neurozarr measured is under ``.data``.
Nothing runs until a result is asked for, and every step reads the same version.
"""

import ast
import difflib
import operator
import os
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .errors import ValidationError
from .index import _TEXT, _place
from .query import (And, Cmp, Exists, InSessions, Not, Or, Quant, _compare, _rename_sub, _scalar_match,
					child_mask, mask, show)
from .units import UNITS, Hz, Quantity, Unit, V, s, year

if TYPE_CHECKING:
	import pandas as pd

	from .plan import Layout, Piece, ReadPlan
	from .repo import Repo

LEVELS = ("subject", "session", "recording", "channel", "event", "window", "segment")
_ANCESTORS: dict[str, tuple[str, ...]] = {
	"subject": (), "session": ("subject",), "recording": ("subject", "session"),
	"channel": ("subject", "session", "recording"), "event": ("subject", "session", "recording"),
	# a window: one stretch of a recording, all its channels; a segment: one channel in one window
	"window": ("subject", "session", "recording"),
	"segment": ("subject", "session", "recording", "channel", "window")}
_MEASURED = ("window", "segment")  # levels made of neurozarr's statistics, no source fields
_BELOW = {level: tuple(other for other in LEVELS if level in _ANCESTORS[other]) for level in LEVELS}
FAMILY = {"channel": "ch", "event": "ev"}
ALIASES_ATTR = "_neurozarr_aliases"
_ID = "\x00id"
_KEY_COLUMN = {"subject": "sub", "session": "ses", "recording": "path"}

# Standard names: BIDS's, where BIDS defines the field, with the unit BIDS stores it in
STANDARD: dict[str, dict[str, Unit | None]] = {
	"subject": {"age": year, "sex": None, "handedness": None},
	"session": {},
	"recording": {"task": None, "run": None, "acq": None, "datatype": None, "SamplingFrequency": Hz,
				  "PowerLineFrequency": Hz, "RecordingDuration": s, "EEGReference": None, "Manufacturer": None},
	"channel": {"name": None, "type": None, "units": None, "status": None, "status_description": None,
				"sampling_frequency": Hz, "low_cutoff": Hz, "high_cutoff": Hz, "notch": Hz},
	"event": {"onset": s, "duration": s, "trial_type": None, "value": None, "sample": None, "response_time": s},
}
# Names that mean exactly the same thing. Kept short on purpose: a wrong alias gives
# wrong answers quietly, which is worse than "no such field" (so gender is not sex).
SYNONYMS: dict[str, tuple[tuple[str, ...], ...]] = {
	"subject": (("age", "age_years"),),
	"recording": (("SamplingFrequency", "sampling_rate", "SamplingRate"), ("PowerLineFrequency", "line_freq")),
	"channel": (("name", "channel_name"),),
	"event": (("trial_type", "event_type"), ("response_time", "reaction_time", "rt")),
}
# What neurozarr computed from the data itself: field -> (index column, unit)
DATA: dict[str, dict[str, tuple[str, Unit | None]]] = {
	"recording": {"sfreq": ("sfreq", Hz), "duration": ("duration_s", s), "n_channels": ("n_channels", None),
				  "n_samples": ("n_samples", None), "nbytes": ("nbytes", None), "dtype": ("dtype", None),
				  "shape": ("shape", None), "chunks": ("chunks", None), "codec": ("codec", None),
				  "kind": ("kind", None), "n_columns": ("n_columns", None), "uri": ("uri", None),
				  "media_type": ("media_type", None), "prefix": ("prefix", None),
				  "stats_window": ("stats_window_s", s)},
	"channel": {k: (f"ch.data.{k}", V) for k in ("min", "max", "mean", "rms", "window_rms_min", "window_rms_max",
												 "window_mean_min", "window_mean_max")},
	"segment": {**{k: (f"seg.{k}", V) for k in ("min", "max", "mean", "rms")},
				"start": ("seg.start", s), "stop": ("seg.stop", s), "index": ("seg.index", None)},
	"window": {"start": ("win.start", s), "stop": ("win.stop", s), "index": ("win.index", None)},
}
_NOT_SOURCE = {"path", "sub", "ses"} | {column for column, _ in DATA["recording"].values()}


def _norm(name: str) -> str:
	return re.sub(r"[\s_\-.]", "", name).lower()


# ---- conditions, as Python ---------------------------------------------------------------

@dataclass(frozen=True)
class Ref:
	level: str
	name: str
	data: bool = False

	def __str__(self) -> str:
		return f"{self.level}{'.data' if self.data else ''}.{'id' if self.name == _ID else self.name}"


@dataclass(frozen=True)
class Leaf:
	ref: Ref
	op: str  # == != < <= > >= in like exists
	value: Any = None


@dataclass(frozen=True)
class Q:
	"""``level.any / all / none / count(part)``: about the things at ``level`` below."""
	level: str
	mode: str
	part: Any
	op: str = ">"
	k: int = 0


def _text_of(node: Any) -> str:
	if node is None:
		return "(everything)"
	if isinstance(node, Leaf):
		return f"{node.ref}.exists()" if node.op == "exists" else f"{node.ref} {node.op} {node.value!r}"
	if isinstance(node, Q):
		inner = "" if node.part is None else _text_of(node.part)
		return f"{node.level}.{node.mode}({inner})" + (f" {node.op} {node.k}" if node.mode == "count" else "")
	if isinstance(node, Not):
		return f"~({_text_of(node.part)})"
	if isinstance(node, (And, Or)):
		return f" {'&' if isinstance(node, And) else '|'} ".join(
			f"({_text_of(p)})" if isinstance(p, (And, Or)) else _text_of(p) for p in node.parts)
	return show(node)


class Cond:
	"""A condition. Combine with ``&``, ``|`` and ``~`` (parentheses around each side)."""

	__slots__ = ("node",)

	def __init__(self, node: Any):
		self.node = node

	def __and__(self, other: "Cond") -> "Cond":
		return Cond(And((self.node, _cond(other).node)))

	def __or__(self, other: "Cond") -> "Cond":
		return Cond(Or((self.node, _cond(other).node)))

	def __invert__(self) -> "Cond":
		return Cond(Not(self.node))

	def __bool__(self) -> bool:
		raise TypeError("combine conditions with & | ~ (parentheses around each side), not and / or / not")

	def __repr__(self) -> str:
		return f"<Cond {_text_of(self.node)}>"


def _cond(value: Any) -> Cond:
	if not isinstance(value, Cond):
		raise TypeError(f"expected a condition, got {value!r}")
	return value


class Field:
	"""One field of a level: compare it (``==`` ``!=`` ``<`` ``<=`` ``>`` ``>=``) to get a condition."""

	def __init__(self, ref: Ref):
		self._ref = ref

	def _cmp(self, op: str, value: Any) -> Cond:
		if isinstance(value, (Field, Cond)):
			raise TypeError(f"compare {self._ref} with a value, not with {value!r}")
		return Cond(Leaf(self._ref, op, value))

	def __eq__(self, value: Any) -> Cond:  # type: ignore[override]
		return self._cmp("==", value)

	def __ne__(self, value: Any) -> Cond:  # type: ignore[override]
		return self._cmp("!=", value)

	def __lt__(self, value: Any) -> Cond:
		return self._cmp("<", value)

	def __le__(self, value: Any) -> Cond:
		return self._cmp("<=", value)

	def __gt__(self, value: Any) -> Cond:
		return self._cmp(">", value)

	def __ge__(self, value: Any) -> Cond:
		return self._cmp(">=", value)

	__hash__ = None  # type: ignore[assignment]

	def __bool__(self) -> bool:
		raise TypeError(f"{self._ref} is a field, not a condition: compare it with a value")

	def isin(self, values: Any) -> Cond:
		"""Equal to any of ``values``."""
		return self._cmp("in", tuple(values))

	def like(self, pattern: str) -> Cond:
		"""Matches a wildcard pattern: ``*`` any text, ``?`` one character (``"movie*"``)."""
		return self._cmp("like", pattern)

	def between(self, low: Any, high: Any) -> Cond:
		"""``low <= field <= high``."""
		return Cond(And((Leaf(self._ref, ">=", low), Leaf(self._ref, "<=", high))))

	def exists(self) -> Cond:
		"""Has a value."""
		return Cond(Leaf(self._ref, "exists"))

	def missing(self) -> Cond:
		"""Has no value."""
		return ~self.exists()

	def __repr__(self) -> str:
		return f"<Field {self._ref}>"


class Count:
	"""``level.count(...)``: compare it with a number to get a condition."""

	def __init__(self, level: str, part: Any):
		self._level, self._part = level, part

	def _cmp(self, op: str, k: Any) -> Cond:
		if isinstance(k, bool) or not isinstance(k, int):
			raise TypeError("compare a count with a whole number")
		return Cond(Q(self._level, "count", self._part, op, k))

	def __eq__(self, k: Any) -> Cond:  # type: ignore[override]
		return self._cmp("==", k)

	def __ne__(self, k: Any) -> Cond:  # type: ignore[override]
		return self._cmp("!=", k)

	def __lt__(self, k: Any) -> Cond:
		return self._cmp("<", k)

	def __le__(self, k: Any) -> Cond:
		return self._cmp("<=", k)

	def __gt__(self, k: Any) -> Cond:
		return self._cmp(">", k)

	def __ge__(self, k: Any) -> Cond:
		return self._cmp(">=", k)

	__hash__ = None  # type: ignore[assignment]


def _combine(level: str, conds: tuple[Any, ...], fields: dict[str, Any]) -> Any:
	"""Conditions (and ``name=value`` equalities on ``level``'s fields), all of which must hold."""
	parts = [(parse_condition(c) if isinstance(c, str) else _cond(c)).node for c in conds]
	parts += [Leaf(Ref(level, name), "==", value) for name, value in fields.items()]
	if not parts:
		return None
	return parts[0] if len(parts) == 1 else And(tuple(parts))


class Level:
	"""The fields of one level: ``subject.age``, ``subject["odd name"]``, ``subject.id``;
	``recording.data.sfreq`` for what neurozarr measured. ``channel.any(...)``,
	``.all``, ``.none`` and ``.count(...) >= k`` are conditions on the things below."""

	def __init__(self, name: str, data: bool = False):
		self._name, self._data = name, data

	def __getattr__(self, name: str) -> Field:
		if name.startswith("_"):
			raise AttributeError(name)
		return Field(Ref(self._name, name, self._data))

	def __getitem__(self, name: str) -> Field:
		return Field(Ref(self._name, name, self._data))

	@property
	def data(self) -> "Level":
		"""What neurozarr computed from the data (``recording.data.sfreq``, ``channel.data.rms``)."""
		return Level(self._name, True)

	@property
	def id(self) -> Field:
		"""The identity: subject label, session label, recording path."""
		return Field(Ref(self._name, _ID))

	def any(self, *conds: Any, **fields: Any) -> Cond:
		"""At least one of these below matches (all the conditions, the same one)."""
		return Cond(Q(self._name, "any", _combine(self._name, conds, fields)))

	def all(self, *conds: Any, **fields: Any) -> Cond:
		"""Every one of these below matches (true when there are none)."""
		return Cond(Q(self._name, "all", _combine(self._name, conds, fields)))

	def none(self, *conds: Any, **fields: Any) -> Cond:
		"""None of these below matches."""
		return Cond(Q(self._name, "none", _combine(self._name, conds, fields)))

	def count(self, *conds: Any, **fields: Any) -> Count:
		"""How many below match: compare it (``recording.count(recording.task == "rest") >= 2``)."""
		return Count(self._name, _combine(self._name, conds, fields))

	def __repr__(self) -> str:
		return f"<Level {self._name}{'.data' if self._data else ''}>"


subject, session, recording, channel, event, window, segment = (Level(name) for name in LEVELS)


# ---- conditions, as text (for the command line and URLs) --------------------------------

_ENV: dict[str, Any] = {**{name: Level(name) for name in LEVELS}, **UNITS}
_METHODS = {"any", "all", "none", "count", "isin", "like", "between", "exists", "missing"}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
			ast.Gt: operator.gt, ast.GtE: operator.ge}


def parse_condition(text: str) -> Cond:
	"""A condition written as text, with the same names as in Python:
	``"subject.age < 12 and channel.any(channel.status == 'bad')"``. Read with
	:mod:`ast` and interpreted -- never evaluated as Python."""
	try:
		tree = ast.parse(text, mode="eval")
	except SyntaxError as exc:
		raise ValidationError(f"can't parse {text!r}: {exc.msg}") from exc
	result = _interpret(tree.body)
	if not isinstance(result, Cond):
		raise ValidationError(f"{text!r} is not a condition")
	return result


def _interpret(node: ast.AST) -> Any:
	if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool)):
		return node.value
	if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
		return [_interpret(e) for e in node.elts]
	if isinstance(node, ast.Name):
		if node.id in _ENV:
			return _ENV[node.id]
		raise ValidationError(f"unknown name {node.id!r}: a field starts with its level ({', '.join(LEVELS)})")
	if isinstance(node, ast.Attribute) and not node.attr.startswith("_"):
		base = _interpret(node.value)
		if isinstance(base, Level) and node.attr not in _METHODS:
			return getattr(base, node.attr)
	if isinstance(node, ast.Subscript):
		base, key = _interpret(node.value), _interpret(node.slice)
		if isinstance(base, Level) and isinstance(key, str):
			return base[key]
	if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _METHODS:
		owner = _interpret(node.func.value)
		if isinstance(owner, (Level, Field)):
			return getattr(owner, node.func.attr)(*[_interpret(a) for a in node.args],
												  **{k.arg: _interpret(k.value) for k in node.keywords if k.arg})
	if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
		left, right = _interpret(node.left), _interpret(node.right)
		if isinstance(right, Unit) and isinstance(left, (int, float)):
			return right * left
		if isinstance(left, Unit) and isinstance(right, (int, float)):
			return left * right
	if isinstance(node, ast.UnaryOp):
		operand = _interpret(node.operand)
		if isinstance(node.op, ast.USub) and isinstance(operand, (int, float)):
			return -operand
		if isinstance(node.op, ast.Not) and isinstance(operand, Cond):
			return ~operand
	if isinstance(node, ast.BoolOp):
		conds = [_cond(_interpret(v)) for v in node.values]
		out = conds[0]
		for c in conds[1:]:
			out = out & c if isinstance(node.op, ast.And) else out | c
		return out
	if isinstance(node, ast.Compare):
		terms = [_interpret(t) for t in [node.left, *node.comparators]]
		results = []
		for left, op, right in zip(terms, node.ops, terms[1:]):
			if isinstance(op, (ast.In, ast.NotIn)) and isinstance(left, Field) and isinstance(right, list):
				results.append(left.isin(right) if isinstance(op, ast.In) else ~left.isin(right))
			elif type(op) in _COMPARE and (isinstance(left, (Field, Count)) or isinstance(right, (Field, Count))):
				results.append(_COMPARE[type(op)](left, right))
			else:
				raise ValidationError(f"can't compare {ast.unparse(node)!r}")
		out = results[0]
		for r in results[1:]:
			out = out & r
		return out
	raise ValidationError(f"can't use {ast.unparse(node)!r} in a condition")


# ---- names -> index columns ------------------------------------------------------------

class Resolver:
	"""Finds the column a field names in one version of one store: its exact original
	name first, then a declared alias, then the same name spelt differently, then a
	synonym. Remembers how each was found, for ``explain()``."""

	def __init__(self, repo: "Repo", version: str | None, staged: bool = False):
		self.repo, self.version = repo, version
		self.summary = repo._summary(version)
		columns: set[str] = set()
		if self.summary is not None:
			table = self.summary.table
			columns = set(table.header.get("sets", {})) | {c[5:] for c in table.columns if c.startswith("zmin.")} \
				| {c for c in table.columns if c.startswith("participant.")}
		self._columns = columns
		aliases = (repo._dataset_attrs(version) or {}).get(ALIASES_ATTR) or {}
		pending = getattr(repo, "_pending_aliases", None)
		self.aliases: dict[str, dict[str, dict[str, Any]]] = pending if pending is not None and staged \
			else cast("dict[str, dict[str, dict[str, Any]]]", aliases)
		self.notes: dict[str, str] = {}
		self._sessions: list[tuple[str, str, dict[str, Any]]] | None = None

	def sessions(self) -> list[tuple[str, str, dict[str, Any]]]:
		"""Every session: (subject, session, its attributes)."""
		if self._sessions is None:
			headers = self.repo._subject_headers(self.version)
			self._sessions = sorted((sub, ses, dict((header.get("session_attrs") or {}).get(ses) or {}))
									for sub, header in headers.items() for ses in header.get("sessions", []))
		return self._sessions

	def originals(self, level: str) -> dict[str, str]:
		"""Field names as the source files have them -> index column."""
		if level == "subject":
			return {c[len("participant."):]: c for c in self._columns if c.startswith("participant.")}
		if level == "session":
			return {k: f"session.{k}" for k in sorted({k for _, _, attrs in self.sessions() for k in attrs})}
		if level in _MEASURED:
			return {}
		if level in FAMILY:
			prefix = FAMILY[level] + "."
			return {c[len(prefix):]: c for c in self._columns
					if c.startswith(prefix) and not c.startswith(prefix + "data.")}
		out = {c[len("meta."):]: c for c in self._columns if c.startswith("meta.")}
		out.update({c: c for c in self._columns if "." not in c and c not in _NOT_SOURCE})  # entities win
		return out

	def _standard_unit(self, level: str, name: str) -> Unit | None:
		key = _norm(name)
		group = next((g for g in SYNONYMS.get(level, ()) if key in {_norm(x) for x in g}), (name,))
		names = {_norm(x) for x in group}
		return next((unit for std, unit in STANDARD.get(level, {}).items() if _norm(std) in names), None)

	def _column_unit(self, level: str, original: str) -> Unit | None:
		for entry in self.aliases.get(level, {}).values():
			if entry.get("column") == original and entry.get("unit"):
				return UNITS[entry["unit"]]
		return self._standard_unit(level, original)

	def columns(self, ref: Ref) -> tuple[list[tuple[str, Unit | None]], Unit | None]:
		"""The index columns a field reads (several: whichever each row has, first first),
		each with its unit, and the unit the field itself is compared in."""
		if ref.name == _ID:
			if ref.level in FAMILY or ref.level in _MEASURED:
				raise ValidationError(f"{ref.level}s have no id of their own: use their fields, or recording.id")
			return [(_KEY_COLUMN[ref.level], None)], None
		if ref.data:
			table = DATA.get(ref.level, {})
			if ref.name not in table:
				raise self._unknown(ref, list(table))
			column, unit = table[ref.name]
			return [(column, unit)], unit
		originals = self.originals(ref.level)
		if ref.name in originals:
			unit = self._column_unit(ref.level, ref.name)
			return [(originals[ref.name], unit)], unit
		wanted = self._standard_unit(ref.level, ref.name)
		declared = self.aliases.get(ref.level, {}).get(ref.name)
		if declared:
			name = declared["column"]
			if name not in originals:
				raise ValidationError(f"{ref} is declared as {name!r}, which no {ref.level} has")
			self.notes[str(ref)] = f"{name!r} (declared)"
			unit = UNITS[declared["unit"]] if declared.get("unit") else wanted
			return [(originals[name], unit)], wanted or unit
		key = _norm(ref.name)
		group = next((g for g in SYNONYMS.get(ref.level, ()) if key in {_norm(x) for x in g}), ())
		for how, names in (("spelling", [n for n in originals if _norm(n) == key]),
						   ("synonym", [n for n in originals if _norm(n) in {_norm(x) for x in group}])):
			if names:
				names = sorted(names, key=lambda n: (n != ref.name, n))
				self._one_per_subject(ref, [originals[n] for n in names])
				self.notes[str(ref)] = " / ".join(repr(n) for n in names) + f" ({how})"
				return [(originals[n], self._column_unit(ref.level, n) or wanted) for n in names], wanted
		raise self._unknown(ref, list(originals) + list(STANDARD.get(ref.level, {})))

	def _one_per_subject(self, ref: Ref, columns: list[str]) -> None:
		"""Several columns for one name is fine across subjects (merged datasets), not
		within one: then which one is meant has to be declared."""
		if len(columns) < 2 or self.summary is None:
			return
		table = self.summary.table
		if ref.level == "subject":
			present = np.array([[v is not None for v in table.values(c)] for c in columns])
		else:
			present = np.array([self.summary.has_column(c) for c in columns])
		both = np.nonzero(present.sum(axis=0) > 1)[0]
		if both.size:
			names = [c.split(".", 1)[-1] for c in columns]
			raise ValidationError(f"{ref} could mean any of {names} (subject {self.summary.subjects[both[0]]} has "
								  f"more than one): say which with repo.aliases.set({ref}, ...)")

	def _unknown(self, ref: Ref, candidates: list[str]) -> ValidationError:
		lower = {c.lower(): c for c in candidates}
		close = [lower[c] for c in difflib.get_close_matches(ref.name.lower(), list(lower), n=3, cutoff=0.6)]
		elsewhere = [level for level in LEVELS if level != ref.level and ref.name in self.originals_quiet(level)]
		hint = f"; did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
		if elsewhere:
			hint += f" ({ref.name!r} is a {' and '.join(elsewhere)} field)"
		if not ref.data and ref.level in DATA and ref.name in DATA[ref.level]:
			hint += f" (measured from the data: {ref.level}.data.{ref.name})"
		what = f"{ref.level} data field" if ref.data else f"{ref.level} field"
		return ValidationError(f"no {what} {ref.name!r}{hint}")

	def originals_quiet(self, level: str) -> dict[str, str]:
		return {} if level == "session" and self._sessions is None else self.originals(level)

	def _value(self, ref: Ref, value: Any, unit: Unit | None, wanted: Unit | None) -> Any:
		if isinstance(value, (list, tuple)):
			return tuple(self._value(ref, v, unit, wanted) for v in value)
		if isinstance(value, Quantity):
			if unit is None:
				raise ValidationError(f"{ref} has no known unit: compare it with a plain number "
									  "(or declare its unit with repo.aliases.set)")
			if value.dim != unit.dim:
				raise ValidationError(f"{ref} is a {unit.dim} value, not {value.dim}")
			return value.si / unit.si
		if isinstance(value, (int, float)) and not isinstance(value, bool) and unit and wanted and unit.si != wanted.si:
			return value * wanted.si / unit.si  # in the field's unit -> in the column's
		return value

	def resolve(self, node: Any, level: str) -> Any:
		"""A condition at ``level`` -> an expression on index columns (``Q`` kept, its part
		resolved at its own level)."""
		if node is None:
			return None
		if isinstance(node, (And, Or)):
			return type(node)(tuple(self.resolve(p, level) for p in node.parts))
		if isinstance(node, Not):
			return Not(self.resolve(node.part, level))
		if isinstance(node, Q):
			if node.level not in _BELOW[level]:
				raise ValidationError(f"{node.level}.{node.mode}(...) is about {node.level}s below each {level}, "
									  f"and {node.level}s are not below {level}s")
			return Q(node.level, node.mode, self.resolve(node.part, node.level), node.op, node.k)
		ref = node.ref
		if ref.level != level and ref.level not in _ANCESTORS[level]:
			hint = f": use {ref.level}.any({ref} ...)" if ref.level in _BELOW[level] else ""
			raise ValidationError(f"{ref} is about {ref.level}s, which are not {level}s or above them{hint}")
		candidates, wanted = self.columns(ref)
		exprs: list[Any] = []
		for column, unit in candidates:
			if node.op == "exists":
				exprs.append(Exists(column))
			elif node.op == "like":
				if not isinstance(node.value, str):
					raise ValidationError(f"{ref}.like() takes a text pattern")
				exprs.append(Cmp(column, "like", node.value))
			else:
				exprs.append(Cmp(column, node.op, self._value(ref, node.value, unit, wanted)))
		if node.op in ("==", "in"):
			self._check_values(ref, [c for c, _ in candidates], node.value if node.op == "in" else (node.value,))
		if len(exprs) == 1:
			return exprs[0]
		if node.op == "exists":
			return Or(tuple(exprs))
		# whichever the row has, the first one first
		return Or(tuple(And((*[Not(Exists(c)) for c, _ in candidates[:i]], e)) if i else e for i, e in enumerate(exprs)))

	def _known_values(self, column: str) -> list[str] | None:
		"""Every text value a column takes in this version, when the summary knows them all."""
		if self.summary is None:
			return None
		table = self.summary.table
		if column.startswith("participant."):
			return sorted({str(v) for v in table.values(column) if v is not None})
		if column.startswith("session."):
			key = column[len("session."):]
			return sorted({str(a[key]) for _, _, a in self.sessions() if a.get(key) is not None})
		spec = table.header.get("sets", {}).get(column)
		return list(spec["values"]) if spec and "values" in spec else None  # Bloom filters only: can't list them

	def _check_values(self, ref: Ref, columns: list[str], values: Any) -> None:
		"""Warn about a text value no row has: most often a typo, which would quietly match nothing."""
		texts = [v for v in values if isinstance(v, str)]
		if not texts:
			return
		known: set[str] = set()
		for column in columns:
			found = self._known_values(column)
			if found is None:
				return
			known.update(found)
		for value in texts:
			if value in known:
				continue
			lower = {k.lower(): k for k in known}
			close = [lower[c] for c in difflib.get_close_matches(value.lower(), list(lower), n=3, cutoff=0.6)]
			hint = f"; did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
			message = f"no {ref.level} has {ref} == {value!r}{hint}"
			self.notes[f"{ref} == {value!r}"] = "no such value" + hint
			warnings.warn(message, UserWarning, stacklevel=5)

	def standard_name(self, level: str, original: str) -> str:
		for name, entry in self.aliases.get(level, {}).items():
			if entry.get("column") == original:
				return name
		key = _norm(original)
		group = next((g for g in SYNONYMS.get(level, ()) if key in {_norm(x) for x in g}), (original,))
		names = {_norm(x) for x in group}
		return next((std for std in STANDARD.get(level, {}) if _norm(std) in names), original)


# ---- results -----------------------------------------------------------------------------

Part = tuple[Any, np.ndarray, "str | None", Any]  # a QueryResult part: (table, rows, sub, context)


def _context(part: Part) -> "tuple[dict[str, Any] | None, Callable[[Any], np.ndarray] | None]":
	"""The subject-level values a part's rows were matched with, for evaluating again."""
	_, _, sub, context = part
	if sub is not None:
		return context, None
	summary, row_subject = context
	cache: dict[Any, np.ndarray] = {}

	def participant(e: Any) -> np.ndarray:
		if e not in cache:
			cache[e] = np.array([_scalar_match(e, v) for v in summary.table.values(e.column)] + [False])
		return cache[e][row_subject]
	return None, participant


def _table_values(table: Any, name: str, rows: np.ndarray) -> list[Any]:
	values = table.values(name, rows)
	if name + _TEXT in table.header["columns"]:  # a packed column held both ways
		values = [t if v is None else v for v, t in zip(values, table.values(name + _TEXT, rows))]
	return cast("list[Any]", values)


@dataclass
class _Result:
	"""What one level holds after a step: ``keys`` in order, and for recordings, channels
	and events the index rows they come from (``chunks``: (part, rows or child rows))."""

	level: str
	keys: list[Any]
	chunks: list[tuple[Part, np.ndarray]] = field(default_factory=list)
	view_of: Any = None
	plan: dict[str, Any] | None = None
	frame: dict[str, np.ndarray] | None = None  # windows and segments: their statistics, one entry each

	def subjects(self) -> list[str]:
		if self.level == "subject":
			return list(self.keys)
		if self.level == "session":
			return [sub for sub, _ in self.keys]
		return [p.split("/", 1)[0] for p in self.recordings()]

	def sessions(self) -> list[tuple[str, str | None]]:
		if self.level == "session":
			return list(self.keys)
		return [(place["sub"], place["ses"]) for place in map(_place, self.recordings())]

	def recordings(self) -> list[str]:
		return list(self.keys) if self.level == "recording" else [key[0] for key in self.keys]

	def keys_at(self, level: str) -> list[Any]:
		"""Each thing's key at ``level`` (its own, or an ancestor's)."""
		if level == self.level:
			return list(self.keys)
		if level == "subject":
			return self.subjects()
		if level == "session":
			return cast("list[Any]", self.sessions())
		if level == "recording":
			return cast("list[Any]", self.recordings())
		if self.level == "segment":  # (recording, channel, window) -> its channel or window
			return [(p, c) for p, c, _ in self.keys] if level == "channel" else [(p, w) for p, _, w in self.keys]
		raise ValueError(f"{level}s are not above {self.level}s")


@dataclass
class Step:
	level: str
	text: str
	matches: int
	notes: dict[str, str]
	plan: dict[str, Any] | None


@dataclass
class ChainExplanation:
	"""How each step of a chain was answered."""

	version: str
	steps: list[Step]

	def __str__(self) -> str:
		lines = [f"version   {self.version}"]
		for i, step in enumerate(self.steps, 1):
			lines.append(f"step {i}    {step.level}s where {step.text}: {step.matches:,} match")
			for name, how in step.notes.items():
				lines.append(f"          {name} -> {how}")
			if step.matches < 0:
				lines[-1] = f"step {i}    {step.level}s where {step.text}"
			if step.plan and "cache" in step.plan:
				lines.append(f"          {step.plan['cache']}")
			if step.plan and "statistics_read" in step.plan:
				p = step.plan
				lines.append(f"          per-window statistics read for {p['candidates']:,} recordings: "
							 f"{p['statistics_read'] / 1e6:,.2f} MB (their data: {p['data_bytes'] / 1e6:,.1f} MB, not read)")
			if step.plan:
				sources = " · ".join(f"{k}: {v:,}" for k, v in step.plan.get("sources", {}).items() if v)
				lines.append(f"          {step.plan.get('subjects', 0):,} subjects -> {step.plan.get('kept', 0):,} after the "
							 f"summary; {step.plan.get('rows_checked', 0):,} rows checked ({sources or 'no index'})")
		return "\n".join(lines)


@dataclass
class Child:
	"""One channel or event: its recording, its position there, and its fields."""

	recording: str
	index: int
	fields: dict[str, Any]

	def __getitem__(self, name: str) -> Any:
		return self.fields[name]


class Selection:
	"""A chain of steps, run when a result is asked for (``len``, ``ids``, ``df``,
	iterating, ``count``, ``distinct``, ``stats``, ``explain``). Start one with
	``repo.select``; every step returns a new Selection."""

	def __init__(self, repo: "Repo", version: str | None, resolver: Resolver,
				 steps: tuple[tuple[str, Any, str, Any, str | None], ...] = (),
				 order: "tuple[Field, bool] | None" = None, limit: int | None = None,
				 within: "frozenset[str] | None" = None, keep: "frozenset[Any] | None" = None):
		self._repo, self._version, self._resolver = repo, version, resolver
		# each step: (level, its condition on index columns, as text, as written, kind of item)
		self._steps, self._order, self._limit = steps, order, limit
		self._within, self._keep = within, keep  # only these subjects; only these results (diffs)
		self._cache: tuple[_Result, list[Step]] | None = None

	def _variant(self, **changes: Any) -> "Selection":
		fields = {"steps": self._steps, "order": self._order, "limit": self._limit, "within": self._within,
				  "keep": self._keep, **changes}
		return Selection(self._repo, self._version, self._resolver, **fields)

	def _replay(self, other: "Selection") -> "Selection":
		"""``other``'s steps, written again here: resolved in this version (its own names)."""
		out = self
		for level, _, _, node, kind in other._steps:
			out = out._step(level, () if node is None else (Cond(node),), {}, kind)
		return out

	@classmethod
	def root(cls, repo: "Repo", version: str | None = None) -> "Selection":
		try:  # pinned: a commit between two steps can't mix versions
			pinned: str | None = repo._pin(version)
		except Exception:  # nothing committed yet
			pinned = version
		return cls(repo, pinned, Resolver(repo, pinned, staged=version is None))

	def at(self, version: str) -> "Selection":
		"""The same selection in another version (any version name)."""
		if self._steps:
			raise ValidationError("pick the version first: repo.select.at(version).subjects(...)")
		return Selection.root(self._repo, version)

	@property
	def level(self) -> str | None:
		return self._steps[-1][0] if self._steps else None

	# ---- steps

	def _step(self, level: str, conds: tuple[Any, ...], fields: dict[str, Any], kind: str | None = None) -> "Selection":
		node = _combine(level, conds, fields)
		expr = self._resolver.resolve(node, level)  # unknown names fail here, not later
		if kind is not None:
			expr = Cmp("kind", "==", kind) if expr is None else And((expr, Cmp("kind", "==", kind)))
		text = _text_of(node) + (f" (kind {kind})" if kind else "")
		return self._variant(steps=(*self._steps, (level, expr, text, node, kind)), order=None, limit=None)

	def subjects(self, *conds: Any, **fields: Any) -> "Selection":
		"""Subjects: those meeting the conditions (of those kept so far, or with something kept)."""
		return self._step("subject", conds, fields)

	def sessions(self, *conds: Any, **fields: Any) -> "Selection":
		"""Sessions meeting the conditions."""
		return self._step("session", conds, fields)

	def recordings(self, *conds: Any, **fields: Any) -> "Selection":
		"""Recordings meeting the conditions."""
		return self._step("recording", conds, fields, kind="recording")

	def items(self, *conds: Any, kind: str | None = None, **fields: Any) -> "Selection":
		"""Recordings, tables, arrays and files (``kind`` one of those) meeting the conditions."""
		return self._step("recording", conds, fields, kind=kind)

	def channels(self, *conds: Any, **fields: Any) -> "Selection":
		"""Channels meeting the conditions (each condition on one and the same channel)."""
		return self._step("channel", conds, fields)

	def events(self, *conds: Any, **fields: Any) -> "Selection":
		"""Events meeting the conditions."""
		return self._step("event", conds, fields)

	def windows(self, *conds: Any, **fields: Any) -> "Selection":
		"""Windows -- stretches of a recording (1 s unless written otherwise), all its
		channels -- meeting the conditions: ``segment.count(segment.data.rms > 150 * uV) >= 3``."""
		return self._step("window", conds, fields)

	def segments(self, *conds: Any, **fields: Any) -> "Selection":
		"""Segments -- one channel in one window -- meeting the conditions, from the
		statistics kept per window: ``segment.data.rms > 200 * uV``. The catalog rules out
		channels that can't match; only the rest's statistics are read, never the data."""
		return self._step("segment", conds, fields)

	def sort(self, by: Field, descending: bool = False) -> "Selection":
		"""Ordered by a field (missing values last); the default order is by path."""
		return self._variant(order=(by, descending))

	def limit(self, n: int) -> "Selection":
		"""At most the first ``n``."""
		return self._variant(limit=n)

	# ---- running

	def _run(self) -> tuple[_Result, list[Step]]:
		if not self._steps:
			raise ValidationError("pick a level first: repo.select.subjects(...), .recordings(...) ...")
		if self._cache is None:
			result, trace = self._base()
			if self._keep is not None:
				result = _take(result, np.array([i for i, k in enumerate(result.keys) if k in self._keep], dtype=np.intp))
			if self._order is not None or self._limit is not None:
				order = np.arange(len(result.keys))
				if self._order is not None:
					values = self._field_values(result, self._order[0])
					present = [i for i, v in enumerate(values) if v is not None]
					absent = [i for i, v in enumerate(values) if v is None]
					present.sort(key=lambda i: _sort_key(values[i]), reverse=self._order[1])
					order = np.array(present + absent, dtype=np.intp)
				if self._limit is not None:
					order = order[:self._limit]
				result = _take(result, order)
			self._cache = (result, trace)
		return self._cache

	def _evaluate(self, within: "frozenset[str] | None") -> tuple[_Result, list[Step]]:
		"""Every step, in order (among ``within`` subjects only, if given)."""
		result: _Result | None = None if within is None else _Result("subject", sorted(within))
		trace: list[Step] = []
		for level, expr, text, _, _ in self._steps:
			result = self._eval(level, expr, result)
			notes = {k: v for k, v in self._resolver.notes.items() if k in text}
			trace.append(Step(level, text, len(result.keys), notes, result.plan))
		assert result is not None
		return result, trace

	# ---- the result cache: each chain's matches per version, on disk; a later version
	# searches again only the subjects that changed (a chain never looks across subjects)

	_CACHE_FROM = 0.05  # seconds: cheaper searches aren't worth a file
	_CACHE_MAX = 200_000  # matches: bigger results aren't kept

	def _signature(self) -> str | None:
		"""What a cached result must have been computed from: the store, the steps as the
		index sees them (after names were resolved in this version), and the code."""
		import hashlib
		if self._within is not None or getattr(self._repo, "_pending_aliases", None) is not None \
				or os.environ.get("NEUROZARR_RESULT_CACHE", "1") == "0" or self._version is None:
			return None
		text = repr((str(self._repo.target), [(level, expr, kind) for level, expr, _, _, kind in self._steps],
					 self._resolver.aliases, self._repo._package_version()))
		return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()

	def _base(self) -> tuple[_Result, list[Step]]:
		import json
		import time
		from .index import _disk_dir
		signature = self._signature()
		if signature is None:
			return self._evaluate(self._within)
		path = _disk_dir().parent / "results" / f"{signature}.json"
		level = self._steps[-1][0]
		entry: dict[str, Any] | None = None
		try:
			entry = json.loads(path.read_text())
		except (OSError, ValueError):
			pass
		if entry is not None and entry.get("version") == self._version:
			result = self._from_keys(level, [_key(k) for k in entry["keys"]], entry.get("frame"))
			return result, self._cached_trace(result, "from the result cache")
		started = time.perf_counter()
		changed = self._changed_since(entry.get("version")) if entry is not None else None
		total = self._resolver.summary.table.n if self._resolver.summary is not None else 0
		if entry is not None and changed is not None and len(changed) <= total // 2:
			fresh, _ = self._evaluate(frozenset(changed))
			old = [_key(k) for k in entry["keys"]]
			kept = [i for i, k in enumerate(old) if _subject_of(k) not in changed]
			keys = [old[i] for i in kept] + list(fresh.keys)
			frame = None
			if entry.get("frame") is not None:
				fresh_frame = _frame_columns(fresh)
				frame = {c: [entry["frame"][c][i] for i in kept] + fresh_frame[c] for c in entry["frame"]}
			order = sorted(range(len(keys)), key=lambda i: _key_order(keys[i]))
			keys = [keys[i] for i in order]
			frame = None if frame is None else {c: [v[i] for i in order] for c, v in frame.items()}
			result = self._from_keys(level, keys, frame)
			trace = self._cached_trace(result, f"cached at an earlier version; {len(changed):,} of {total:,} "
											   "subjects changed since, searched again")
		else:
			result, trace = self._evaluate(None)
		if time.perf_counter() - started >= self._CACHE_FROM and len(result.keys) <= self._CACHE_MAX:
			try:
				path.parent.mkdir(parents=True, exist_ok=True)
				part = path.with_suffix(f".{os.getpid()}.tmp")
				part.write_text(json.dumps({"version": self._version, "keys": [list(k) if isinstance(k, tuple) else k
																			   for k in result.keys],
											"frame": _frame_columns(result) if result.frame is not None else None}))
				os.replace(part, path)
			except OSError:
				pass  # a cache: not being able to write it changes nothing
		return result, trace

	def _changed_since(self, version: str | None) -> set[str] | None:
		"""Subjects whose snapshot differs between ``version`` and this one (None: unknown)."""
		if version is None:
			return None
		try:
			before, after = self._repo._manifest(version), self._repo._manifest(self._version)
		except Exception:  # noqa: BLE001 -- a version this store doesn't have: start over
			return None
		if before is None or after is None:
			return None
		a, b = before.subject_snapshots, after.subject_snapshots
		return {sub for sub in a.keys() | b.keys() if a.get(sub) != b.get(sub)}

	def _cached_trace(self, result: _Result, how: str) -> list[Step]:
		*inner, (level, _, text, _, _) = self._steps
		steps = [Step(lv, tx, -1, {}, None) for lv, _, tx, _, _ in inner]
		return [*steps, Step(level, text, len(result.keys), {k: v for k, v in self._resolver.notes.items() if k in text},
							 {**(result.plan or {}), "cache": how})]

	def _from_keys(self, level: str, keys: list[Any], frame: dict[str, list[Any]] | None) -> _Result:
		"""A result rebuilt from its keys (and, for windows and segments, their statistics):
		the catalog rows they come from, read for those recordings only."""
		if level == "subject":
			return _Result("subject", list(keys))
		if level == "session":
			return _Result("session", [tuple(k) for k in keys])
		paths = sorted({k if level == "recording" else k[0] for k in keys})
		found = self._query(Cmp("path", "in", tuple(paths))) if paths else None
		where: dict[str, tuple[int, int]] = {}  # path -> (part, row)
		parts: list[Part] = [] if found is None else list(found._parts)
		for p, part in enumerate(parts):
			table, rows = part[0], part[1]
			for row in rows.tolist():
				where[table.paths[row]] = (p, row)
		family = {"channel": "ch", "event": "ev", "segment": "ch"}.get(level)
		positions: list[tuple[int, int]] = []
		for k in keys:
			p, row = where[k if level == "recording" else k[0]]
			if family is None:
				positions.append((p, row))
			else:
				positions.append((p, int(parts[p][0].child_offsets(family)[row]) + int(k[1])))
		chunks: list[tuple[Part, np.ndarray]] = []
		for p, idx in positions:  # consecutive keys of one part: one chunk
			if chunks and chunks[-1][0] is parts[p]:
				chunks[-1] = (parts[p], np.append(chunks[-1][1], idx))
			else:
				chunks.append((parts[p], np.array([idx], dtype=np.intp)))
		plan = dict(found._plan) if found is not None else {}
		view_of = None if found is None else found._view_of
		if level not in _MEASURED:
			return _Result(level, list(keys), chunks, view_of, plan)
		assert frame is not None
		built: dict[str, Any] = {c: np.array([np.nan if v is None else v for v in vals], dtype=float)
								 for c, vals in frame.items()}
		built["part"] = np.array([p for p, _ in positions], dtype=np.intp)
		built["row"] = np.array([where[k[0]][1] for k in keys], dtype=np.intp)
		if level == "segment":
			built["child"] = np.array([i for _, i in positions], dtype=np.intp)
		built["path"] = np.array([k[0] for k in keys], dtype=object)
		return _Result(level, list(keys), [(c[0], c[1]) for c in chunks], view_of, plan, built)

	# ---- versions

	def diff(self, other: str) -> "ChainDiff":
		"""This selection in this version against ``other`` (any version name): what was
		added, removed, and changed -- its fields, or its data. Only subjects whose snapshot
		differs are searched; the rest can't differ (a chain never looks across subjects)."""
		after = Selection.root(self._repo, other)._replay(self)
		base = self._variant(order=None, limit=None, keep=None)
		changed = base._changed_since(after._version)
		if changed is None:
			raise ValidationError(f"can't compare with {other!r}")
		within = frozenset(changed)
		a, b = base._variant(within=within), after._variant(within=within)
		ra, rb = a._run()[0], b._run()[0]
		ka, kb = set(ra.keys), set(rb.keys)
		rows_a = dict(zip(ra.keys, a._infos(ra))) if ra.keys else {}
		rows_b = dict(zip(rb.keys, b._infos(rb))) if rb.keys else {}
		touched = self._touched(after._version, changed)
		changes: dict[Any, list[str]] = {}
		for key in ka & kb:
			fields = sorted(c for c in set(rows_a[key]) | set(rows_b[key]) if not _same(rows_a[key].get(c), rows_b[key].get(c)))
			what = [f"fields: {', '.join(fields)}"] if fields else []
			data = _data_changed(key, rb.level, touched)
			if data:
				what.append(data)
			if what:
				changes[key] = what
		return ChainDiff(self._version, after._version, after._variant(within=within, keep=frozenset(kb - ka)),
						 base._variant(within=within, keep=frozenset(ka - kb)),
						 after._variant(within=within, keep=frozenset(changes)), changes,
						 len(changed), self._resolver.summary.table.n if self._resolver.summary is not None else 0)

	def since(self, version: str) -> "Selection":
		"""Of this selection, what is new or changed since ``version``."""
		d = Selection.root(self._repo, version)._replay(self).diff(self._version or self._repo._branch)
		return self._variant(within=d.added._within, keep=frozenset((d.added._keep or frozenset()) | set(d.changes)))

	def _touched(self, other: str | None, subjects: set[str]) -> dict[str, dict[str, set[str]]]:
		"""Per changed subject, its items whose data or metadata changed between the versions."""
		out: dict[str, dict[str, set[str]]] = {}
		try:
			found = self._repo.diff(self._version, other)["subjects"]
		except Exception:  # noqa: BLE001 -- histories that don't meet: data changes unknown
			return {sub: {"unknown": set()} for sub in subjects}
		for sub, entry in found.items():
			out[sub] = {"data": {f"{sub}/{p}" for p in entry.get("changed", []) + entry.get("added", [])},
						"attrs": {f"{sub}/{p}" for p in entry.get("attrs", [])}}
		return out

	def _eval(self, level: str, expr: Any, previous: _Result | None) -> _Result:
		if level == "subject":
			return self._eval_subjects(expr, previous)
		if level == "session":
			return self._eval_sessions(expr, previous)
		restrict: list[Any] = []
		paths: set[str] | None = None
		same: set[Any] | None = None  # keys at this level the previous step allows
		parents: dict[str, set[Any]] = {}  # keys of a level above this one (below a recording) it allows
		if previous is not None:
			if previous.level == "subject":
				restrict.append(Cmp("sub", "in", tuple(previous.keys)))
			elif previous.level == "session":
				restrict.append(InSessions(frozenset(previous.keys)))
			else:
				paths = set(previous.recordings())
				restrict.append(Cmp("sub", "in", tuple(sorted({p.split("/", 1)[0] for p in paths}))))
				if level != "recording" and (previous.level == level or level in _ANCESTORS[previous.level]):
					same = set(previous.keys_at(level))  # up (or the same level): what is kept below
				elif previous.level in _ANCESTORS[level] and previous.level != "recording":
					parents[previous.level] = set(previous.keys)  # down from a channel or a window
		if level == "recording":
			return self._eval_items(expr, restrict, paths)
		if level == "segment":
			return self._eval_segments(expr, restrict, paths, same, parents)
		if level == "window":
			return self._eval_windows(expr, restrict, paths, same)
		return self._eval_children(level, expr, restrict, paths, same)

	def _query(self, expr: Any) -> Any:
		return self._repo.query(expr, version=self._version)

	def _eval_subjects(self, expr: Any, previous: _Result | None) -> _Result:
		summary = self._resolver.summary
		if summary is None:
			return _Result("subject", [])
		allowed = set(previous.subjects()) if previous is not None else None
		keep = self._subject_mask(expr)
		return _Result("subject", [s for s, ok in zip(summary.subjects, keep) if ok and (allowed is None or s in allowed)])

	def _subject_mask(self, expr: Any) -> np.ndarray:
		summary = self._resolver.summary
		assert summary is not None
		if expr is None:
			return np.ones(summary.table.n, dtype=bool)
		if isinstance(expr, (And, Or, Not)):
			return self._combine_masks(expr, self._subject_mask)
		if isinstance(expr, Q):
			counts = self._counts(expr, "subject")
			return _holds(expr, np.array([counts.get(s, 0) for s in summary.subjects]))
		return mask(_rename_sub(expr), summary.table)

	def _eval_sessions(self, expr: Any, previous: _Result | None) -> _Result:
		rows = self._resolver.sessions()
		if previous is None:
			allowed = None
		elif previous.level == "subject":
			subs = set(previous.keys)
			allowed = {(sub, ses) for sub, ses, _ in rows if sub in subs}
		else:
			allowed = cast("set[tuple[str, str]]", set(previous.sessions()))
		keep = self._session_mask(expr, rows)
		return _Result("session", [(sub, ses) for (sub, ses, _), ok in zip(rows, keep)
								   if ok and (allowed is None or (sub, ses) in allowed)])

	def _session_mask(self, expr: Any, rows: list[tuple[str, str, dict[str, Any]]]) -> np.ndarray:
		if expr is None:
			return np.ones(len(rows), dtype=bool)
		if isinstance(expr, (And, Or, Not)):
			return self._combine_masks(expr, lambda e: self._session_mask(e, rows))
		if isinstance(expr, Q):
			counts = self._counts(expr, "session")
			return _holds(expr, np.array([counts.get((sub, ses), 0) for sub, ses, _ in rows], dtype=np.int64))
		column = expr.column
		if column.startswith("participant."):
			summary = self._resolver.summary
			by_subject = dict(zip(summary.subjects, summary.table.values(column))) if summary is not None else {}
			values = [by_subject.get(sub) for sub, _, _ in rows]
		elif column.startswith("session."):
			values = [attrs.get(column[len("session."):]) for _, _, attrs in rows]
		else:
			values = [sub if column == "sub" else ses for sub, ses, _ in rows]
		return np.array([_scalar_match(expr, v) for v in values], dtype=bool)

	def _combine_masks(self, expr: Any, each: Callable[[Any], np.ndarray]) -> np.ndarray:
		if isinstance(expr, Not):
			return ~each(expr.part)
		masks = [each(p) for p in expr.parts]
		out = masks[0].copy()
		for m in masks[1:]:
			out = out & m if isinstance(expr, And) else out | m
		return out

	def _counts(self, q: Q, at: str, within: _Result | None = None) -> Counter[Any]:
		"""How many things at ``q.level`` match (or, for ``all``, fail) per thing at ``at``
		(among the recordings ``within`` holds, if given)."""
		if q.mode == "all":
			if q.part is None:
				return Counter()
			part = Not(q.part)
		else:
			part = q.part
		return Counter(self._eval(q.level, part, within).keys_at(at))

	def _lower(self, expr: Any, keep: str | None = None) -> Any:
		"""Conditions the index's row masks can evaluate: on channels and events as
		``Quant``, on session attributes as the set of sessions that meet them, on windows
		and segments as the recordings that meet them (``keep``: a level whose own
		conditions stay as they are, evaluated by the caller)."""
		if expr is None or isinstance(expr, (InSessions, Quant)):
			return expr
		if isinstance(expr, (And, Or)):
			return type(expr)(tuple(self._lower(p, keep) for p in expr.parts))
		if isinstance(expr, Not):
			return Not(self._lower(expr.part, keep))
		if isinstance(expr, Q) and expr.level == keep:
			return Q(expr.level, expr.mode, self._lower(expr.part, keep), expr.op, expr.k)
		if isinstance(expr, Q) and expr.level in _MEASURED:  # answered from the statistics: as paths
			counts = self._counts(expr, "recording")
			if bool(_holds(expr, np.zeros(1, dtype=np.int64))[0]):  # none / all / count < k: those that fail, out
				return Not(Cmp("path", "in", tuple(sorted(p for p, n in counts.items() if not _holds(expr, np.array([n]))[0]))))
			return Cmp("path", "in", tuple(sorted(p for p, n in counts.items() if _holds(expr, np.array([n]))[0])))
		if isinstance(expr, Q):
			return Quant(FAMILY[expr.level], expr.mode, self._lower(expr.part), expr.op, expr.k)
		if expr.column.startswith("session."):
			rows = self._resolver.sessions()
			return InSessions(frozenset((sub, ses) for (sub, ses, _), ok in zip(rows, self._session_mask(expr, rows)) if ok))
		return expr

	# ---- windows and segments: per-window statistics, beside each recording's data

	def _candidates(self, weak: Any, restrict: list[Any], paths: set[str] | None) -> tuple[Any, list[tuple[Part, np.ndarray]]]:
		"""Recordings with per-window statistics that may hold a match, by the catalog alone."""
		found = self._query(And((Exists("stats_window_s"), *restrict, *([weak] if weak is not None else []))))
		chunks = []
		for part in found._parts:
			table, rows = part[0], part[1]
			if paths is not None:
				names = table.paths
				rows = rows[np.fromiter((names[i] in paths for i in rows), dtype=bool, count=len(rows))]
			if len(rows):
				chunks.append((part, rows))
		return found, chunks

	def _frame_mask(self, expr: Any, frame: dict[str, Any], parts: list[Part], level: str) -> np.ndarray:
		"""Which windows or segments of ``frame`` match: their own statistics compared
		directly, anything above them (channel, recording, ...) evaluated once per row of the
		catalog and spread to them."""
		n = len(frame["win.index"])
		if expr is None:
			return np.ones(n, dtype=bool)
		if isinstance(expr, (And, Or, Not)):
			return self._combine_masks(expr, lambda e: self._frame_mask(e, frame, parts, level))
		if isinstance(expr, Q):  # a window's segments
			counts = self._counts(expr, "window", _Result("recording", sorted(set(frame["path"]))))
			found = np.array([counts.get((p, int(w)), 0) for p, w in zip(frame["path"], frame["win.index"])], dtype=np.int64)
			return _holds(expr, found)
		if isinstance(expr, (Cmp, Exists)) and expr.column.startswith(("seg.", "win.")):
			column = frame[expr.column]
			present = ~np.isnan(column)
			if isinstance(expr, Exists):
				return present
			if expr.op == "like" or any(not isinstance(v, (int, float)) or isinstance(v, bool)
										for v in (expr.value if expr.op in ("in", "not in") else (expr.value,))):
				raise ValidationError(f"{expr.column.replace('seg.', 'segment.data.').replace('win.', 'window.data.')} "
									  "is a number: compare it with numbers")
			with np.errstate(invalid="ignore"):
				if expr.op in ("in", "not in"):
					hit = np.isin(column, np.array(expr.value, dtype=float))
					return present & (hit if expr.op == "in" else ~hit)
				return present & _compare(column, expr.op, expr.value)
		out = np.zeros(n, dtype=bool)
		for i, part in enumerate(parts):  # about a channel or the recording: once per row, then spread
			here = frame["part"] == i
			if not here.any():
				continue
			subject_values, participant = _context(part)
			if level == "segment":
				out[here] = child_mask(expr, part[0], "ch", subject_values, participant)[frame["child"][here]]
			else:
				out[here] = mask(expr, part[0], subject_values, participant)[frame["row"][here]]
		return out

	def _eval_windows(self, expr: Any, restrict: list[Any], paths: set[str] | None, same: set[Any] | None) -> _Result:
		lowered = self._lower(expr, keep="segment")
		found, recs = self._candidates(_weaken(lowered), restrict, paths)
		parts: list[Part] = []
		pieces: dict[str, list[np.ndarray]] = {k: [] for k in ("part", "row", "win.index", "win.start", "win.stop")}
		names: list[str] = []
		for part, rows in recs:  # a recording's windows follow from the catalog: no statistics read
			table = part[0]
			parts.append(part)
			window_s, sfreq, n_samples = (table.num(c)[rows] for c in ("stats_window_s", "sfreq", "n_samples"))
			for row, ws, fs, ns in zip(rows, window_s, sfreq, n_samples):
				width = max(1, round(ws * fs))
				k = -(-int(ns) // width)
				index = np.arange(k)
				pieces["part"].append(np.full(k, len(parts) - 1))
				pieces["row"].append(np.full(k, row))
				pieces["win.index"].append(index.astype(float))
				pieces["win.start"].append(index * width / fs)
				pieces["win.stop"].append(np.minimum((index + 1) * width, ns) / fs)
				names.extend([table.paths[row]] * k)
		frame = _frame(pieces, names)
		keep = self._frame_mask(lowered, frame, parts, "window")
		keys = [(p, int(w)) for p, w in zip(frame["path"], frame["win.index"])]
		if same is not None:
			keep &= np.fromiter((k in same for k in keys), dtype=bool, count=len(keys))
		return self._measured_result("window", frame, keep, parts, "row", found._view_of, dict(found._plan))

	def _eval_segments(self, expr: Any, restrict: list[Any], paths: set[str] | None, same: set[Any] | None,
					   parents: dict[str, set[Any]]) -> _Result:
		lowered = self._lower(expr)
		weak = _weaken(lowered)  # what a channel must have for a segment of it to match: from the catalog
		found, recs = self._candidates(Quant("ch", "any", weak), restrict, paths)
		todo: list[tuple[int, int, np.ndarray]] = []  # (part, recording row, its candidate channels' rows)
		parts: list[Part] = []
		for part, rows in recs:
			table = part[0]
			parts.append(part)
			offsets = table.child_offsets("ch")
			picked = np.zeros(table.n, dtype=bool)
			picked[rows] = True
			hits = np.repeat(picked, np.diff(offsets))
			if weak is not None:
				hits &= child_mask(weak, table, "ch", *_context(part))
			children = np.nonzero(hits)[0]
			owners = np.asarray(np.searchsorted(offsets, children, side="right")) - 1
			if "channel" in parents:
				allowed = parents["channel"]
				ok = np.array([(table.paths[r], int(c - offsets[r])) in allowed for c, r in zip(children, owners)], dtype=bool)
				children, owners = children[ok], owners[ok]
			for row in np.unique(owners):
				todo.append((len(parts) - 1, int(row), children[owners == row]))
		loaded = self._load_windows(found, [(parts[i], row) for i, row, _ in todo])
		pieces: dict[str, list[np.ndarray]] = {k: [] for k in (
			"part", "row", "child", "seg.channel", "win.index", "win.start", "win.stop",
			"seg.min", "seg.max", "seg.mean", "seg.rms")}
		names: list[str] = []
		read = 0
		for (i, row, children), got in zip(todo, loaded):
			if got is None:
				continue
			values, window_s = got
			read += values.nbytes
			table = parts[i][0]
			channels = children - table.child_offsets("ch")[row]
			k = values.shape[2]
			duration = table.num("duration_s")[row]
			index = np.tile(np.arange(k), len(channels))
			start = index * window_s
			pieces["part"].append(np.full(index.size, i))
			pieces["row"].append(np.full(index.size, row))
			pieces["child"].append(np.repeat(children, k))
			pieces["seg.channel"].append(np.repeat(channels, k).astype(float))
			pieces["win.index"].append(index.astype(float))
			pieces["win.start"].append(start)
			pieces["win.stop"].append(np.minimum(start + window_s, duration) if np.isfinite(duration) else start + window_s)
			for j, stat in enumerate(("min", "max", "mean", "rms")):
				pieces[f"seg.{stat}"].append(values[j, channels, :].astype(np.float64).ravel())
			names.extend([table.paths[row]] * index.size)
		frame = _frame(pieces, names)
		frame.update({"seg.start": frame["win.start"], "seg.stop": frame["win.stop"], "seg.index": frame["win.index"]})
		keep = self._frame_mask(lowered, frame, parts, "segment")
		keys = [(p, int(c), int(w)) for p, c, w in zip(frame["path"], frame["seg.channel"], frame["win.index"])]
		if same is not None:
			keep &= np.fromiter((k in same for k in keys), dtype=bool, count=len(keys))
		windows = parents.get("window")
		if windows is not None:
			keep &= np.fromiter(((k[0], k[2]) in windows for k in keys), dtype=bool, count=len(keys))
		data_bytes = sum(int(np.nansum(parts[i][0].num("nbytes")[[row]])) for i, row, _ in todo)
		plan = {**found._plan, "candidates": len(todo), "statistics_read": read, "data_bytes": data_bytes}
		return self._measured_result("segment", frame, keep, parts, "child", found._view_of, plan)

	def _measured_result(self, level: str, frame: dict[str, Any], keep: np.ndarray, parts: list[Part], by: str,
						 view_of: Any, plan: dict[str, Any]) -> _Result:
		frame = {k: v[keep] for k, v in frame.items()}
		keys: list[Any]
		if level == "segment":
			keys = [(p, int(c), int(w)) for p, c, w in zip(frame["path"], frame["seg.channel"], frame["win.index"])]
		else:
			keys = [(p, int(w)) for p, w in zip(frame["path"], frame["win.index"])]
		chunks = []
		for i, part in enumerate(parts):  # the catalog rows each one belongs to, part by part (path order)
			here = frame["part"] == i
			if here.any():
				chunks.append((part, frame[by][here]))
		return _Result(level, keys, chunks, view_of, plan, frame)

	def _load_windows(self, found: Any, rows: list[tuple[Part, int]]) -> "list[tuple[np.ndarray, float] | None]":
		"""Each recording's per-window statistics: one small read each, several at once."""
		from concurrent.futures import ThreadPoolExecutor

		def load(item: tuple[Part, int]) -> "tuple[np.ndarray, float] | None":
			part, row = item
			return self._repo._window_stats(part[0].paths[row], self._version)
		from . import direct
		# locally the work is Python parsing a snapshot and attrs: threads only fought over the
		# GIL (16 threads 421 ms, one 378 ms, 700 recordings); remotely they overlap the waits
		if len(rows) < 2 or isinstance(direct.repo_files(self._repo.target, "_dataset", self._repo._storage_options), Path):
			return [load(r) for r in rows]
		with ThreadPoolExecutor(max_workers=min(16, len(rows))) as pool:
			return list(pool.map(load, rows))

	def _eval_items(self, expr: Any, restrict: list[Any], paths: set[str] | None) -> _Result:
		parts = [p for p in (self._lower(expr), *restrict) if p is not None]
		found = self._query(None if not parts else parts[0] if len(parts) == 1 else And(tuple(parts)))
		chunks = []
		for part in found._parts:
			table, rows = part[0], part[1]
			if paths is not None:
				names = table.paths
				rows = rows[np.fromiter((names[i] in paths for i in rows), dtype=bool, count=len(rows))]
			if len(rows):
				chunks.append(((table, rows, part[2], part[3]), rows))
		keys = [part[0].paths[i] for part, rows in chunks for i in rows]
		return _Result("recording", keys, chunks, found._view_of, found._plan)

	def _eval_children(self, level: str, expr: Any, restrict: list[Any], paths: set[str] | None,
					   same: set[Any] | None) -> _Result:
		family = FAMILY[level]
		lowered = self._lower(expr)
		found = self._query(And((Quant(family, "any", lowered), *restrict)))
		chunks, keys = [], []
		for part in found._parts:
			table, rows = part[0], part[1]
			subject_values, participant = _context(part)
			offsets = table.child_offsets(family)
			picked = np.zeros(table.n, dtype=bool)
			picked[rows] = True
			if paths is not None:
				names = table.paths
				picked[rows] = np.fromiter((names[i] in paths for i in rows), dtype=bool, count=len(rows))
			hits = np.repeat(picked, np.diff(offsets))
			if lowered is not None:
				hits &= child_mask(lowered, table, family, subject_values, participant)
			children = np.nonzero(hits)[0]
			parents = np.asarray(np.searchsorted(offsets, children, side="right")) - 1
			names = table.paths
			these = [(names[p], int(c - offsets[p])) for c, p in zip(children.tolist(), parents.tolist())]
			if same is not None:
				keep = np.array([k in same for k in these], dtype=bool)
				children, these = children[keep], [k for k, ok in zip(these, keep) if ok]
			if len(children):
				chunks.append((part, children))
				keys.extend(these)
		return _Result(level, keys, chunks, found._view_of, found._plan)

	# ---- values

	def _column_values(self, result: _Result, column: str) -> list[Any]:
		"""One index column's value for each thing in ``result`` (own or a parent's)."""
		level = result.level
		if result.frame is not None and column.startswith(("seg.", "win.")):
			return [None if isinstance(v, float) and np.isnan(v) else v for v in result.frame[column].tolist()]
		if level == "subject":
			summary = self._resolver.summary
			if column == "sub" or summary is None:
				return list(result.keys) if column == "sub" else [None] * len(result.keys)
			at = {s: i for i, s in enumerate(summary.subjects)}
			return summary.table.values(column, np.array([at[s] for s in result.keys], dtype=np.intp))
		if level == "session" or column.startswith("session."):
			sessions = result.sessions()
			if column == "sub":
				return [sub for sub, _ in sessions]
			if column == "ses":
				return [ses for _, ses in sessions]
			if column.startswith("session."):
				attrs: dict[Any, dict[str, Any]] = {(sub, ses): a for sub, ses, a in self._resolver.sessions()}
				return [attrs.get(key, {}).get(column[len("session."):]) for key in sessions]
			subjects = _Result("subject", [sub for sub, _ in sessions])
			return self._column_values(subjects, column)
		out: list[Any] = []
		family = "ch" if level == "segment" else FAMILY.get(level)  # a segment's chunks are its channels' rows
		for part, idx in result.chunks:
			table, _, sub, context = part
			rows = idx
			if family is not None:
				if column.startswith(family + "."):
					out.extend(_table_values(table.child(family), column[len(family) + 1:], idx))
					continue
				rows = np.searchsorted(table.child_offsets(family), idx, side="right") - 1
			if column.startswith("participant."):
				if sub is not None:
					out.extend([context.get(column)] * len(rows))
				else:
					summary, row_subject = context
					out.extend(summary.table.values(column, row_subject[rows]))
			else:
				out.extend(_table_values(table, column, rows))
		return out

	def _field_values(self, result: _Result, by: "Field | str") -> list[Any]:
		"""A field's value for each thing in ``result``, in the field's unit."""
		if isinstance(by, str):  # a field of this level by name, or written out ("recording.task")
			by = getattr(Level(result.level), by) if "." not in by else _interpret(ast.parse(by, mode="eval").body)
		if not isinstance(by, Field):
			raise ValidationError(f"{by!r} is not a field")
		ref = by._ref
		if ref.level != result.level and ref.level not in _ANCESTORS[result.level]:
			raise ValidationError(f"{ref} is not a field of {result.level}s or above them")
		candidates, wanted = self._resolver.columns(ref)
		values: list[Any] = [None] * len(result.keys)
		for column, unit in candidates:
			for i, v in enumerate(self._column_values(result, column)):
				if values[i] is None and v is not None:
					if isinstance(v, float) and unit and wanted and unit.si != wanted.si:
						v = v * unit.si / wanted.si
					values[i] = v
		return values

	# ---- results

	def __len__(self) -> int:
		return len(self._run()[0].keys)

	@property
	def ids(self) -> list[Any]:
		"""Subject labels, ``sub/ses`` session ids, recording paths, or (recording, index)
		for channels and events."""
		result = self._run()[0]
		if result.level == "session":
			return [f"{sub}/{ses}" for sub, ses in result.keys]
		return list(result.keys)

	def __iter__(self) -> Iterator[Any]:
		"""Subject and Visit objects, recording/table/array views, or :class:`Child` records."""
		result = self._run()[0]
		if result.level == "subject":
			yield from (self._repo.subject(s) for s in result.keys)
		elif result.level == "session":
			yield from (self._repo.subject(sub).visit(ses) for sub, ses in result.keys)
		elif result.level == "recording":
			for part, rows in result.chunks:
				table = part[0]
				for i, kind in zip(rows, table.values("kind", rows)):
					path = table.paths[i]
					yield result.view_of(path.split("/", 1)[0], path, kind)
		else:  # channels and events by their index in the recording; windows and segments by window
			at = "window" if result.level in _MEASURED else "index"
			for record in self.df.to_dict("records"):
				yield Child(record.pop("recording"), int(record.pop(at)), {str(k): v for k, v in record.items()})

	def first(self) -> Any:
		"""The first one, or None."""
		return next(iter(self.limit(1)), None)

	def to_df(self, names: str = "original") -> "pd.DataFrame":
		"""One row each: ids, then every field of the level (``names="standard"`` for the
		standard names where there is one), then what neurozarr measured (``data.*``)."""
		import pandas as pd
		result = self._run()[0]
		level = result.level
		data: dict[str, list[Any]] = {}
		if level == "subject":
			data["subject"] = list(result.keys)
		elif level == "session":
			data["subject"], data["session"] = [s for s, _ in result.keys], [v for _, v in result.keys]
		elif level == "recording":
			data["path"] = list(result.keys)
		elif level == "segment":
			data["recording"] = [k[0] for k in result.keys]
			data["channel"] = [k[1] for k in result.keys]
			data["channel_name"] = self._column_values(result, "ch.name")
			data["window"] = [k[2] for k in result.keys]
		elif level == "window":
			data["recording"], data["window"] = [k[0] for k in result.keys], [k[1] for k in result.keys]
		else:
			data["recording"] = [p for p, _ in result.keys]
			data["index"] = [i for _, i in result.keys]
		for name, column in sorted(self._resolver.originals(level).items()):
			label = self._resolver.standard_name(level, name) if names == "standard" else name
			data.setdefault(label, self._column_values(result, column))
		for name, (column, _) in DATA.get(level, {}).items():
			data[f"data.{name}"] = self._column_values(result, column)
		return pd.DataFrame(data)

	@property
	def df(self) -> "pd.DataFrame":
		""":meth:`to_df` with the original names."""
		return self.to_df()

	# ---- reading

	def read(self, tmin: Any = None, tmax: Any = None, picks: Any = None, *, dtype: Any = None,
			 edges: str = "pad", missing: str = "nan") -> "ReadPlan":
		"""A plan to read these recordings (or channels) from ``tmin`` to ``tmax`` (seconds,
		or ``10 * s``; default all of it), ``picks`` channels by name or index (recordings
		only). Nothing is read until ``.load()``; ``.explain()`` says what it would take."""
		result = self._run()[0]
		if result.level not in ("recording", "channel"):
			raise ValidationError(f"read() is for recordings and channels; for {result.level}s use around()")
		if result.level == "channel" and picks is not None:
			raise ValidationError("these are channels already: picks is for recordings")
		layouts, owners = self._layouts(result)
		pieces = []
		for key, path, info in zip(result.keys, owners, self._infos(result)):
			layout = layouts.get(path)
			if layout is None:
				continue
			start = 0 if tmin is None else round(_seconds(tmin) * layout.sfreq)
			stop = layout.shape[1] if tmax is None else round(_seconds(tmax) * layout.sfreq)
			rows = [key[1]] if result.level == "channel" else _picks(layout, picks, missing)
			pieces.append(_piece(layout, rows, start, max(start, stop), info))
		return self._plan(pieces, layouts, dtype, edges)

	def around(self, before: Any, after: Any, picks: Any = None, *, dtype: Any = None, edges: str = "pad",
			   missing: str = "nan") -> "ReadPlan":
		"""A plan to read around each event (from ``before`` to ``after`` its onset: ``-0.2 * s,
		0.8 * s``), segment or window (``before`` its start to ``after`` its end). Channels:
		``picks`` by name or index; default a segment's own channel, else all of them."""
		result = self._run()[0]
		if result.level not in ("event", "segment", "window"):
			raise ValidationError(f"around() is for events, segments and windows; for {result.level}s use read()")
		lo, hi = _seconds(before), _seconds(after)
		if result.level == "event":
			anchors = [(t, t) for t in self._column_values(result, "ev.onset")]
		else:
			anchors = list(zip(result.frame["win.start"].tolist(), result.frame["win.stop"].tolist())) \
				if result.frame is not None else []
		layouts, owners = self._layouts(result)
		pieces = []
		for key, path, info, (first, last) in zip(result.keys, owners, self._infos(result), anchors):
			layout = layouts.get(path)
			if layout is None or first is None:
				continue
			start = round((float(first) + lo) * layout.sfreq)
			stop = start + round((float(last) - float(first) + hi - lo) * layout.sfreq)
			rows = [key[1]] if result.level == "segment" and picks is None else _picks(layout, picks, missing)
			pieces.append(_piece(layout, rows, start, max(start, stop), info))
		return self._plan(pieces, layouts, dtype, edges)

	def _plan(self, pieces: list["Piece"], layouts: dict[str, "Layout"], dtype: Any, edges: str) -> "ReadPlan":
		from .plan import ReadPlan
		label = " -> ".join(f"{level}s({text})" for level, _, text, _, _ in self._steps)
		return ReadPlan(pieces, layouts, dtype, edges, stored=lambda path: self._repo._data_refs(path, self._version),
						direct=lambda path: self._repo._direct_recording(path, self._version), label=label,
						version=self._version, hooks=self._repo)

	def _infos(self, result: _Result) -> list[dict[str, Any]]:
		"""One dict of fields per thing in ``result`` (its row of ``df``)."""
		frame = self.to_df()
		if result.level == "recording":
			frame = frame.rename(columns={"path": "recording"})
		return cast("list[dict[str, Any]]", frame.to_dict("records"))

	def _layouts(self, result: _Result) -> "tuple[dict[str, Layout], list[str]]":
		"""The catalog's description of each recording ``result`` touches, and each thing's recording."""
		from .plan import Layout
		layouts: dict[str, Layout] = {}
		owners: list[str] = []
		family = {"channel": "ch", "event": "ev", "segment": "ch"}.get(result.level)
		for part, idx in result.chunks:
			table = part[0]
			rows = idx if family is None else np.asarray(np.searchsorted(table.child_offsets(family), idx, side="right")) - 1
			for row in rows.tolist():
				path = table.paths[row]
				owners.append(path)
				if path in layouts:
					continue
				one = np.array([row])
				shape, chunks, dtype = (table.values(c, one)[0] for c in ("shape", "chunks", "dtype"))
				sfreq, nbytes = table.num("sfreq")[row], table.num("nbytes")[row]
				if not (shape and chunks and dtype) or not np.isfinite(sfreq) or str(shape).count("x") != 1:
					continue  # not a 2-D recording with a sampling rate: nothing to plan
				offsets = table.child_offsets("ch")
				names = tuple(str(n) for n in table.child("ch").values("name", np.arange(offsets[row], offsets[row + 1])))
				layouts[path] = Layout(
					path, cast("tuple[int, int]", tuple(map(int, str(shape).split("x")))),
					cast("tuple[int, int]", tuple(map(int, str(chunks).split("x")))), float(sfreq),
					np.dtype(str(dtype)).itemsize, int(nbytes) if np.isfinite(nbytes) else 0, names,
					_opener(result.view_of, path))
		return layouts, owners

	def spans(self) -> "pd.DataFrame":
		"""Windows (or one channel's segments) that follow each other, merged into time
		intervals: recording, (channel,) start, stop, and how many windows each spans."""
		import pandas as pd
		result = self._run()[0]
		if result.frame is None:
			raise ValidationError("spans() merges windows or segments: end the chain with .windows() or .segments()")
		starts, stops = result.frame["win.start"], result.frame["win.stop"]
		rows: list[dict[str, Any]] = []
		for i in sorted(range(len(result.keys)), key=lambda i: result.keys[i]):
			key = result.keys[i]
			group, window = key[:-1], key[-1]
			last = rows[-1] if rows else None
			if last is not None and last["_group"] == group and last["_last"] + 1 == window:
				last.update(stop=float(stops[i]), windows=last["windows"] + 1, _last=window)
			else:
				rows.append({"_group": group, "_last": window, "recording": key[0],
							 **({"channel": key[1]} if result.level == "segment" else {}),
							 "start": float(starts[i]), "stop": float(stops[i]), "windows": 1})
		columns = ["recording", *(["channel"] if result.level == "segment" else []), "start", "stop", "windows"]
		return pd.DataFrame([{k: r[k] for k in columns} for r in rows], columns=columns)

	def count(self, by: "Field | str | None" = None) -> "int | dict[Any, int]":
		"""How many; with ``by``, how many per value of a field (of this level or above)."""
		result = self._run()[0]
		if by is None:
			return len(result.keys)
		counts = Counter(self._field_values(result, by))
		return dict(sorted(counts.items(), key=lambda kv: (kv[0] is None, _sort_key(kv[0]))))

	def distinct(self, by: "Field | str") -> list[Any]:
		"""The values a field takes, sorted."""
		return sorted({v for v in self._field_values(self._run()[0], by) if v is not None}, key=_sort_key)

	def stats(self, by: "Field | str") -> dict[str, float]:
		"""n, min, median, mean and max of a numeric field."""
		values = np.array([v for v in self._field_values(self._run()[0], by) if isinstance(v, (int, float))], dtype=float)
		if not values.size:
			return {"n": 0}
		return {"n": int(values.size), "min": float(values.min()), "median": float(np.median(values)),
				"mean": float(values.mean()), "max": float(values.max())}

	def explain(self) -> ChainExplanation:
		"""Each step: its condition, how each name was found, and how much it read."""
		return ChainExplanation(self._version or "(nothing committed)", self._run()[1])

	def __repr__(self) -> str:
		if not self._steps:
			return "<Selection: pick a level>"
		return f"<Selection {' -> '.join(f'{level}s' for level, *_ in self._steps)}>"


def _opener(view_of: Any, path: str) -> Callable[[], Any]:
	return lambda: view_of(path.split("/", 1)[0], path, "recording")


def _seconds(value: Any) -> float:
	if isinstance(value, Quantity):
		if value.dim != "s":
			raise ValidationError(f"expected a time, got {value!r}")
		return value.si
	if isinstance(value, (int, float)) and not isinstance(value, bool):
		return float(value)
	raise ValidationError(f"expected seconds, got {value!r}")


def _picks(layout: "Layout", picks: Any, missing: str) -> list[int | None]:
	"""Channel picks -> each one's row in this recording (None: it has no such channel)."""
	if picks is None:
		return list(range(layout.shape[0]))
	rows: list[int | None] = []
	for pick in [picks] if isinstance(picks, (str, int)) else list(picks):
		if isinstance(pick, int) and not isinstance(pick, bool):
			row: int | None = pick if -layout.shape[0] <= pick < layout.shape[0] else None
			row = None if row is None else row % layout.shape[0]
		else:
			row = layout.names.index(str(pick)) if str(pick) in layout.names else None
		if row is None and missing == "error":
			raise ValidationError(f"{layout.path} has no channel {pick!r}")
		rows.append(row)
	return rows


def _piece(layout: "Layout", rows: list[int | None], start: int, stop: int, info: dict[str, Any]) -> "Piece":
	from .plan import Piece
	names = [layout.names[r] if r is not None and r < len(layout.names) else (str(r) if r is not None else None)
			 for r in rows]
	return Piece(layout.path, rows, start, stop, {**info, "recording": layout.path, "channels": names})


@dataclass
class ChainDiff:
	"""A selection in two versions: ``added``, ``removed`` and ``changed`` (each a
	Selection), and for each changed one what changed (``changes``)."""

	before: str | None
	after: str | None
	added: Selection
	removed: Selection
	changed: Selection
	changes: dict[Any, list[str]]
	compared: int  # subjects searched in both versions
	subjects: int

	@property
	def df(self) -> "pd.DataFrame":
		import pandas as pd
		rows = [{"id": k, "status": "added"} for k in self.added.ids]
		rows += [{"id": k, "status": "removed"} for k in self.removed.ids]
		rows += [{"id": k, "status": "changed", "what": "; ".join(self.changes[k])} for k in self.changed._run()[0].keys]
		return pd.DataFrame(rows, columns=["id", "status", "what"])

	def explain(self) -> str:
		return "\n".join([
			f"versions  {self.before} -> {self.after}",
			f"searched  {self.compared:,} of {self.subjects:,} subjects (the others' snapshots are the same in both)",
			f"result    {len(self.added):,} added, {len(self.removed):,} removed, {len(self.changes):,} changed"])

	def __repr__(self) -> str:
		return f"<ChainDiff +{len(self.added)} -{len(self.removed)} ~{len(self.changes)}>"


def _key(value: Any) -> Any:
	"""A key as JSON gives it back: lists -> tuples."""
	return tuple(value) if isinstance(value, list) else value


def _subject_of(key: Any) -> str:
	path = key if isinstance(key, str) else key[0]
	return str(path).split("/", 1)[0]


def _key_order(key: Any) -> tuple[Any, ...]:
	return (key,) if isinstance(key, str) else tuple("" if v is None else v for v in key)


def _frame_columns(result: _Result) -> dict[str, list[Any]]:
	frame = result.frame or {}
	return {c: [None if isinstance(v, float) and np.isnan(v) else v for v in frame[c].tolist()]
			for c in frame if c.startswith(("seg.", "win."))}


def _same(a: Any, b: Any) -> bool:
	if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
		return True
	try:
		return bool(a == b)
	except (TypeError, ValueError):
		return False


def _data_changed(key: Any, level: str, touched: dict[str, dict[str, set[str]]]) -> str | None:
	"""Whether the data under ``key`` changed between the versions ("data"), or might have."""
	sub = _subject_of(key)
	entry = touched.get(sub)
	if entry is None:
		return None
	if "unknown" in entry:
		return "data: unknown (histories don't meet)"
	if level in ("subject", "session"):
		prefix = sub if level == "subject" else f"{key[0]}/{key[1]}"
		return "contents" if any(p == prefix or p.startswith(prefix + "/") for p in entry["data"] | entry["attrs"]) else None
	path = key if level == "recording" else key[0]
	return "data" if path in entry["data"] else None


def _holds(q: Q, counts: np.ndarray) -> np.ndarray:
	if q.mode == "any":
		return counts > 0
	if q.mode in ("none", "all"):
		return counts == 0
	return _compare(counts, q.op, q.k)


def _sort_key(value: Any) -> tuple[int, Any]:
	return (0, value) if isinstance(value, (int, float)) and not isinstance(value, bool) else (1, str(value))


_SLACK = 1e-6  # per-window statistics are float32: compare the catalog's exact ranges this much wider
# a segment statistic -> the catalog columns holding its lowest and highest value over a channel's windows
_BOUNDS = {"seg.max": (None, "ch.data.max"), "seg.min": ("ch.data.min", None),
		   "seg.rms": ("ch.data.window_rms_min", "ch.data.window_rms_max"),
		   "seg.mean": ("ch.data.window_mean_min", "ch.data.window_mean_max")}


def _weaken(expr: Any) -> Any:
	"""What must hold of a channel (with ``Q``: of a recording) for a segment of it to
	match, from the catalog's ranges; None when nothing can be said. Never rules out a
	segment that matches."""
	if expr is None:
		return None
	if isinstance(expr, And):
		parts = [w for p in expr.parts if (w := _weaken(p)) is not None]
		return None if not parts else parts[0] if len(parts) == 1 else And(tuple(parts))
	if isinstance(expr, Or):
		parts = [_weaken(p) for p in expr.parts]
		return None if any(p is None for p in parts) else Or(tuple(parts))
	if isinstance(expr, Not):
		return None if _measured(expr) else expr
	if isinstance(expr, Q):  # a window's segments, one per channel: k matching need k channels that may match
		if expr.mode == "any":
			return Quant("ch", "any", _weaken(expr.part))
		if expr.mode == "count" and expr.op in (">", ">=") and not _holds(expr, np.zeros(1, dtype=np.int64))[0]:
			return Quant("ch", "count", _weaken(expr.part), expr.op, expr.k)
		return None
	if isinstance(expr, (Cmp, Exists)) and expr.column.startswith(("seg.", "win.")):
		low, high = _BOUNDS.get(expr.column, (None, None))
		if not isinstance(expr, Cmp) or not isinstance(expr.value, (int, float)) or isinstance(expr.value, bool) \
				or expr.op not in ("<", "<=", ">", ">=", "=="):
			return None
		value = expr.value
		below, above = value - abs(value) * _SLACK, value + abs(value) * _SLACK
		need = []
		if expr.op in (">", ">=", "==") and high:
			need.append(Cmp(high, ">=", below))
		if expr.op in ("<", "<=", "==") and low:
			need.append(Cmp(low, "<=", above))
		return None if not need else need[0] if len(need) == 1 else And(tuple(need))
	return expr


def _measured(expr: Any) -> bool:
	if isinstance(expr, Q):
		return True
	if isinstance(expr, (Cmp, Exists)):
		return expr.column.startswith(("seg.", "win."))
	if isinstance(expr, Not):
		return _measured(expr.part)
	return isinstance(expr, (And, Or)) and any(_measured(p) for p in expr.parts)


def _frame(pieces: dict[str, list[np.ndarray]], names: list[str]) -> dict[str, Any]:
	frame: dict[str, Any] = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in pieces.items()}
	for k in ("part", "row", "child"):
		if k in frame:
			frame[k] = frame[k].astype(np.intp)
	frame["path"] = np.array(names, dtype=object)
	return frame


def _take(result: _Result, order: np.ndarray) -> _Result:
	"""``result`` reordered (and cut) to ``order``: one chunk per thing, in that order."""
	keys = [result.keys[i] for i in order]
	frame = None if result.frame is None else {k: v[order] for k, v in result.frame.items()}
	if not result.chunks:
		return _Result(result.level, keys, [], result.view_of, result.plan, frame)
	flat = [(part, idx[j]) for part, idx in result.chunks for j in range(len(idx))]
	chunks = [(flat[i][0], np.array([flat[i][1]])) for i in order]
	return _Result(result.level, keys, chunks, result.view_of, result.plan, frame)


class Aliases:
	"""Names this dataset declares for its fields, stored (and versioned) with it:
	``repo.aliases.set(subject.age, "AgeAtScan")``; with a unit when the column's differs
	from the standard one: ``repo.aliases.set(subject.age, "age_months", unit="month")``."""

	def __init__(self, repo: "Repo"):
		self._repo = repo

	def get(self) -> dict[str, dict[str, dict[str, Any]]]:
		pending = getattr(self._repo, "_pending_aliases", None)
		if pending is not None:
			return {level: dict(names) for level, names in pending.items()}
		stored = (self._repo._dataset_attrs(None) or {}).get(ALIASES_ATTR) or {}
		return {level: dict(names) for level, names in stored.items()}

	def set(self, name: Field, original: str, unit: "Unit | str | None" = None) -> None:
		"""Declare that ``name`` means this dataset's column ``original`` (in ``unit``)."""
		ref = name._ref
		if ref.data or ref.name == _ID:
			raise ValidationError(f"{ref} is neurozarr's own; only source fields take aliases")
		unit_name = unit.name if isinstance(unit, Unit) else unit
		if unit_name is not None and unit_name not in UNITS:
			raise ValidationError(f"unknown unit {unit_name!r}: one of {', '.join(UNITS)}")
		aliases = self.get()
		aliases.setdefault(ref.level, {})[ref.name] = {"column": original, **({"unit": unit_name} if unit_name else {})}
		self._save(aliases)

	def remove(self, name: Field) -> None:
		ref = name._ref
		aliases = self.get()
		aliases.get(ref.level, {}).pop(ref.name, None)
		self._save(aliases)

	def _save(self, aliases: dict[str, dict[str, dict[str, Any]]]) -> None:
		self._repo.set_attrs({ALIASES_ATTR: aliases})
		self._repo._pending_aliases = aliases
