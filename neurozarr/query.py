"""Queries over the index: a small expression language, compiled twice.

``datatype == 'ieeg' and sfreq >= 250 and participant.age < 40`` is parsed with
:mod:`ast` (never evaluated as Python) into comparisons joined by ``and`` / ``or`` /
``not``. It then runs in two passes:

1. **prune** -- per subject, against the summary: can this subject hold a match? Uses
   min/max zone maps for numbers, exact value sets or Bloom filters for categories, and
   evaluates ``sub`` / ``participant.*`` exactly. Conservative: it may keep a subject
   with no match, never drop one with a match.
2. **mask** -- per surviving subject, against its index: a numpy boolean mask over only
   the columns the expression names, comparing dictionary codes as integers.

A missing value never matches a comparison (``!=`` included), as in SQL; ``exists(col)``
tests presence.
"""

import ast
import bisect
import fnmatch
from dataclasses import dataclass
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .errors import ValidationError
from .index import _TEXT, FAMILIES, Summary, Table, _text

if TYPE_CHECKING:
	import pandas as pd

_OPS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
		ast.In: "in", ast.NotIn: "not in"}
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
_KWARG_OPS = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "in": "in"}


@dataclass(frozen=True)
class Cmp:
	column: str
	op: str
	value: Any


@dataclass(frozen=True)
class Exists:
	column: str


@dataclass(frozen=True)
class And:
	parts: tuple[Any, ...]


@dataclass(frozen=True)
class Or:
	parts: tuple[Any, ...]


@dataclass(frozen=True)
class Not:
	part: Any


@dataclass(frozen=True)
class Quant:
	"""A condition on a row's children (``family``: ``ch``, ``ev``): ``any`` / ``none`` /
	``all`` of them match ``part``, or how many do compared by ``op`` with ``k``. Inside
	``part``, a child's own columns keep their family prefix (``ch.name``); anything else
	is about the row the children belong to."""
	family: str
	mode: str  # any, none, all, count
	part: Any
	op: str = ">"
	k: int = 0


@dataclass(frozen=True)
class InSessions:
	"""The row's session, ``(sub, ses)``, is one of these."""
	keys: frozenset[tuple[str, str | None]]


Expr = Cmp | Exists | And | Or | Not | Quant | InSessions


_SELECT_LEVELS = ("subject", "session", "recording", "channel", "event", "window", "segment")


def _column(node: ast.AST) -> str | None:
	if isinstance(node, ast.Name):
		return node.id
	if isinstance(node, ast.Attribute):
		if isinstance(node.value, ast.Name) and node.value.id in _SELECT_LEVELS:
			# repo.select's names (recording.task) parse fine here but name no column, so
			# they silently matched nothing
			hint = f"participant.{node.attr}" if node.value.id == "subject" else node.attr
			raise ValidationError(f"{ast.unparse(node)!r}: query names fields plainly, e.g. {hint!r}; "
								  f"'{node.value.id}.<field>' is repo.select's language")
		base = _column(node.value)
		return None if base is None else f"{base}.{node.attr}"
	if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "col" \
			and len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
		return node.args[0].value
	return None


def _constant(node: ast.AST) -> Any:
	if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool)):
		return node.value
	if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
			and isinstance(node.operand.value, (int, float)):
		return -node.operand.value
	if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
		return tuple(_constant(e) for e in node.elts)
	raise ValidationError(f"expected a value, got {ast.unparse(node)!r}")


def _convert(node: ast.AST) -> Expr:
	if isinstance(node, ast.BoolOp):
		parts = tuple(_convert(v) for v in node.values)
		return And(parts) if isinstance(node.op, ast.And) else Or(parts)
	if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
		return Not(_convert(node.operand))
	if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "exists" and len(node.args) == 1:
		name = _column(node.args[0]) if not isinstance(node.args[0], ast.Constant) else node.args[0].value
		if not isinstance(name, str):
			raise ValidationError("exists() takes one column name")
		return Exists(name)
	if isinstance(node, ast.Compare):
		terms = [node.left, *node.comparators]
		pairs = []
		for left, op, right in zip(terms, node.ops, terms[1:]):
			if type(op) not in _OPS:
				raise ValidationError(f"unsupported operator {type(op).__name__}")
			symbol = _OPS[type(op)]
			if (name := _column(left)) is not None:
				pairs.append(Cmp(name, symbol, _constant(right)))
			elif (name := _column(right)) is not None and symbol in _FLIP:
				pairs.append(Cmp(name, _FLIP[symbol], _constant(left)))
			else:
				raise ValidationError(f"a comparison needs a column on one side: {ast.unparse(node)!r}")
		return pairs[0] if len(pairs) == 1 else And(tuple(pairs))
	raise ValidationError(f"can't use {ast.unparse(node)!r} in a query")


def parse(text: "str | Expr | None" = None, **kwargs: Any) -> Expr | None:
	"""Parse an expression and/or keyword filters into one expression.

	Keywords compare for equality (``task="rest"``), or use a suffix: ``sfreq__ge=250``
	(``eq ne lt le gt ge in``); ``__`` between words stands for a dot
	(``participant__age__lt=40`` is ``participant.age < 40``).
	"""
	parts: list[Expr] = []
	if text is not None and not isinstance(text, str):  # already an expression
		parts.append(text)
	elif text and text.strip():
		try:
			tree = ast.parse(text, mode="eval")
		except SyntaxError as exc:
			raise ValidationError(f"can't parse query {text!r}: {exc.msg}") from exc
		parts.append(_convert(tree.body))
	for key, value in kwargs.items():
		words = key.split("__")
		op = _KWARG_OPS.get(words[-1]) if len(words) > 1 else None
		column = ".".join(words[:-1] if op else words)
		parts.append(Cmp(column, op or "==", tuple(value) if op == "in" else value))
	if not parts:
		return None
	return parts[0] if len(parts) == 1 else And(tuple(parts))


def columns_of(expr: Expr | None, quantified: bool = True) -> set[str]:
	if expr is None:
		return set()
	if isinstance(expr, (Cmp, Exists)):
		return {expr.column}
	if isinstance(expr, InSessions):
		return {"sub", "ses"}
	if isinstance(expr, Quant):
		return columns_of(expr.part) if quantified else set()
	if isinstance(expr, Not):
		return columns_of(expr.part, quantified)
	return set().union(*(columns_of(p, quantified) for p in expr.parts))


# ---- row masks ---------------------------------------------------------------------

def _num_value(value: Any) -> float | None:
	if isinstance(value, bool):
		return None
	if isinstance(value, (int, float)):
		return float(value)
	try:
		return float(value)
	except (TypeError, ValueError):
		return None


def _cmp_mask(table: Table, column: str, op: str, value: Any) -> np.ndarray:
	if op == "like":  # a wildcard pattern, matched against each distinct value's text
		if table.kind_of(column) == "num":
			col = table.num(column)
			distinct = np.unique(col[~np.isnan(col)])
			return np.isin(col, [v for v in distinct if fnmatch.fnmatchcase(_text(float(v)), value)])
		codes, dictionary = table.codes(column)
		wanted = [i for i, v in enumerate(dictionary) if fnmatch.fnmatchcase(v, value)]
		return np.isin(codes, np.array(wanted, dtype=np.int32))
	values = value if op in ("in", "not in") else (value,)
	if table.kind_of(column) == "num":
		numbers = [_num_value(v) for v in values]
		if all(n is not None for n in numbers):
			col = table.num(column)
			present = ~np.isnan(col)
			if op in ("in", "not in"):
				hit = np.isin(col, np.array(numbers, dtype=float))
				return present & (hit if op == "in" else ~hit)
			n = numbers[0]
			with np.errstate(invalid="ignore"):
				result = {"==": col == n, "!=": col != n, "<": col < n, "<=": col <= n,
						  ">": col > n, ">=": col >= n}[op]
			return present & result
	codes, dictionary = table.codes(column)
	present = codes >= 0
	texts = [_text(v) for v in values]
	if op in ("==", "!=", "in", "not in"):
		lookup = table.lookup(column)
		wanted = [lookup[t] for t in texts if t in lookup]
		if len(wanted) == 1:
			hit = codes == wanted[0]
		else:
			hit = np.isin(codes, np.array(wanted, dtype=np.int32))
		return present & (hit if op in ("==", "in") else ~hit)
	# ordering on text: the dictionary is sorted, so codes order as the values do
	cut = texts[0]
	if op == "<":
		return present & (codes < bisect.bisect_left(dictionary, cut))
	if op == "<=":
		return present & (codes < bisect.bisect_right(dictionary, cut))
	if op == ">":
		return present & (codes >= bisect.bisect_right(dictionary, cut))
	return present & (codes >= bisect.bisect_left(dictionary, cut))


def mask(expr: Expr | None, table: Table, subject: dict[str, Any] | None = None,
		 participant: "Callable[[Cmp | Exists], np.ndarray] | None" = None) -> np.ndarray:
	"""Which rows of ``table`` match. Subject-level values (``participant.*``) come from
	``subject`` (one subject's index: the same for every row) or ``participant`` (the packed
	index: a row mask per comparison)."""
	n = table.n
	if expr is None:
		return np.ones(n, dtype=bool)
	if isinstance(expr, Quant):
		child = child_mask(expr.part, table, expr.family, subject, participant)
		if expr.mode == "all":  # every child matches: none fails
			child = ~child
		offsets = table.child_offsets(expr.family)
		hits = np.concatenate([[0], np.cumsum(child, dtype=np.int64)])
		count = hits[offsets[1:]] - hits[offsets[:-1]]
		if expr.mode == "any":
			return cast(np.ndarray, count > 0)
		if expr.mode in ("none", "all"):
			return cast(np.ndarray, count == 0)
		return _compare(count, expr.op, expr.k)
	if isinstance(expr, InSessions):
		subs = [p.split("/", 1)[0] for p in table.paths]
		return np.fromiter(((s, v) in expr.keys for s, v in zip(subs, table.values("ses"))), dtype=bool, count=n)
	family = family_of(expr)
	if isinstance(expr, Not):  # about the row: "not ch.status == 'bad'" is no bad channel
		return ~mask(expr.part, table, subject, participant)
	if family not in (None, _MIXED):  # ch.* / ev.*: true where any of the row's children match
		child = mask(_strip(expr, family), table.child(family))
		offsets = table.child_offsets(family)
		hits = np.concatenate([[0], np.cumsum(child, dtype=np.int64)])
		return cast(np.ndarray, hits[offsets[1:]] > hits[offsets[:-1]])
	if isinstance(expr, And):
		out = np.ones(n, dtype=bool)
		# conditions on one kind of child, joined by "and", must hold for the same child
		same: dict[str, list[Expr]] = {}
		rest: list[Expr] = []
		for part in expr.parts:
			f = family_of(part)
			(same.setdefault(f, []) if f not in (None, _MIXED) else rest).append(part)
		for parts in same.values():
			out &= mask(parts[0] if len(parts) == 1 else And(tuple(parts)), table, subject, participant)
		for part in rest:
			out &= mask(part, table, subject, participant)
		return out
	if isinstance(expr, Or):
		out = np.zeros(n, dtype=bool)
		for part in expr.parts:
			out |= mask(part, table, subject, participant)
		return out
	if expr.column.startswith("participant."):
		if subject is not None:
			return np.full(n, _scalar_match(expr, subject.get(expr.column)))
		if participant is not None:
			return participant(expr)
	# the packed index stores a column that is numeric in some subjects and text in others
	# both ways: each row has a value in at most one half, compared as its subject had it
	halves = [expr.column, expr.column + _TEXT] if expr.column + _TEXT in table.header["columns"] else [expr.column]
	out = np.zeros(n, dtype=bool)
	for column in halves:
		if isinstance(expr, Exists):
			out |= ~np.isnan(table.num(column)) if table.kind_of(column) == "num" else table.codes(column)[0] >= 0
		else:
			out |= _cmp_mask(table, column, expr.op, expr.value)
	return out


def _compare(left: np.ndarray, op: str, right: Any) -> np.ndarray:
	return cast(np.ndarray, {"==": left == right, "!=": left != right, "<": left < right, "<=": left <= right,
							 ">": left > right, ">=": left >= right}[op])


def child_mask(expr: Expr, table: Table, family: str, subject: dict[str, Any] | None = None,
			   participant: "Callable[[Cmp | Exists], np.ndarray] | None" = None) -> np.ndarray:
	"""Which child rows of ``family`` match: their own columns (``ch.name``) are compared
	child by child; anything else is about the row and holds for all of its children."""
	if expr is None:
		return np.ones(int(table.child_offsets(family)[-1]), dtype=bool)
	if isinstance(expr, (And, Or)):
		parts = [child_mask(p, table, family, subject, participant) for p in expr.parts]
		out = parts[0].copy()
		for part in parts[1:]:
			out = out & part if isinstance(expr, And) else out | part
		return out
	if isinstance(expr, Not):
		return ~child_mask(expr.part, table, family, subject, participant)
	if isinstance(expr, (Cmp, Exists)) and expr.column.startswith(family + "."):
		return mask(_strip(expr, family), table.child(family))
	offsets = table.child_offsets(family)
	return np.repeat(mask(expr, table, subject, participant), np.diff(offsets))


_MIXED = "\x00mixed"


def family_of(expr: Expr) -> str | None:
	"""The kind of child an expression is about (``ch``, ``ev``), None if it names no
	child column, _MIXED if it names several kinds or children and rows together."""
	families = {c.split(".", 1)[0] if c.split(".", 1)[0] in FAMILIES and "." in c else None
				for c in columns_of(expr, quantified=False)}
	if _has(expr, (Quant, InSessions)):  # explicit conditions on the row's children or session
		families.add(None)
	return families.pop() if len(families) == 1 else None if not families else _MIXED


def _strip(expr: Expr, family: str) -> Expr:
	"""``ch.type == 'EEG'`` as the channel table sees it: ``type == 'EEG'``."""
	if isinstance(expr, Cmp):
		return Cmp(expr.column[len(family) + 1:], expr.op, expr.value)
	if isinstance(expr, Exists):
		return Exists(expr.column[len(family) + 1:])
	if isinstance(expr, Not):
		return Not(_strip(expr.part, family))
	assert isinstance(expr, (And, Or))
	return type(expr)(tuple(_strip(p, family) for p in expr.parts))


def _scalar_match(expr: "Cmp | Exists", value: Any) -> bool:
	"""One subject-level value against a comparison, with the same rules as the columns:
	missing never matches; numbers compare as numbers when both sides are; else as text."""
	if isinstance(expr, Exists):
		return value is not None
	if value is None:
		return False
	if expr.op == "like":
		return fnmatch.fnmatchcase(_text(value), expr.value)
	targets = expr.value if expr.op in ("in", "not in") else (expr.value,)
	mine, theirs = _num_value(value), [_num_value(t) for t in targets]
	if mine is not None and all(t is not None for t in theirs):
		left: Any = mine
		rights: list[Any] = theirs
	else:
		left, rights = _text(value), [_text(t) for t in targets]
	if expr.op in ("in", "not in"):
		return (left in rights) == (expr.op == "in")
	right = rights[0]
	return {"==": left == right, "!=": left != right, "<": left < right, "<=": left <= right,
			">": left > right, ">=": left >= right}[expr.op]


def subject_values(summary: Summary, i: int, columns: set[str]) -> dict[str, Any]:
	"""The subject-level (``participant.*``) values of summary row ``i`` that are needed."""
	row = np.array([i])
	return {c: summary.table.values(c, row)[0] for c in columns if c.startswith("participant.")}


# ---- subject pruning -----------------------------------------------------------------

def _exact(expr: Expr) -> bool:
	"""Whether the summary answers this exactly (subject-level columns only)."""
	return not _has(expr, (Quant, InSessions)) and all(c == "sub" or c.startswith("participant.") for c in columns_of(expr))


def _has(expr: Any, kinds: tuple[type, ...]) -> bool:
	if isinstance(expr, kinds):
		return True
	if isinstance(expr, Not):
		return _has(expr.part, kinds)
	return isinstance(expr, (And, Or)) and any(_has(p, kinds) for p in expr.parts)


def prune(expr: Expr | None, summary: Summary) -> np.ndarray:
	"""Per subject: may it hold a matching item?"""
	table = summary.table
	n = table.n
	if expr is None:
		return np.ones(n, dtype=bool)
	if isinstance(expr, Quant):  # only "some child matches" says anything about the subject
		zero_matches = bool(_compare(np.zeros(1), expr.op, expr.k)[0])
		some = expr.mode == "any" or (expr.mode == "count" and not zero_matches)
		return prune(expr.part, summary) if some else np.ones(n, dtype=bool)
	if isinstance(expr, InSessions):
		return _among(summary.subjects, {sub for sub, _ in expr.keys})
	if _exact(expr):
		return mask(_rename_sub(expr), table)
	if isinstance(expr, And):
		out = np.ones(n, dtype=bool)
		for part in expr.parts:
			out &= prune(part, summary)
		return out
	if isinstance(expr, Or):
		out = np.zeros(n, dtype=bool)
		for part in expr.parts:
			out |= prune(part, summary)
		return out
	if isinstance(expr, Not):
		return np.ones(n, dtype=bool)  # "not" of a maybe is a maybe
	if isinstance(expr, Exists):
		return summary.has_column(expr.column)
	column, op, value = expr.column, expr.op, expr.value
	values = value if op in ("in", "not in") else (value,)
	if op in ("!=", "not in", "like"):
		return summary.has_column(column)
	if column == "path" and op in ("==", "in"):  # a path starts with its subject's id
		return _among(summary.subjects, {str(v).split("/", 1)[0] for v in values})
	lo, hi = table.num(f"zmin.{column}"), table.num(f"zmax.{column}")
	numbers = [_num_value(v) for v in values]
	zone = np.zeros(n, dtype=bool)
	if all(x is not None for x in numbers):
		with np.errstate(invalid="ignore"):
			for x in numbers:
				zone |= {"==": (lo <= x) & (x <= hi), "in": (lo <= x) & (x <= hi), "<": lo < x, "<=": lo <= x,
						 ">": hi > x, ">=": hi >= x}[op]
	if op in ("==", "in"):
		return zone | summary.may_contain(column, [_text(v) for v in values])
	return zone | summary.has_column(column) & np.isnan(lo)  # ordering on text: keep any subject with it


def _among(names: list[str], wanted: set[str]) -> np.ndarray:
	# a set lookup each: np.isin on object arrays compares every pair (240 ms for 2,500 x 5,000)
	return np.fromiter((name in wanted for name in names), dtype=bool, count=len(names))


def _rename_sub(expr: Expr) -> Expr:
	"""In the summary, a subject's id is its row's ``path``."""
	if isinstance(expr, Cmp):
		return Cmp("path", expr.op, expr.value) if expr.column == "sub" else expr
	if isinstance(expr, Exists):
		return Exists("path") if expr.column == "sub" else expr
	if isinstance(expr, Not):
		return Not(_rename_sub(expr.part))
	assert isinstance(expr, (And, Or))
	return type(expr)(tuple(_rename_sub(p) for p in expr.parts))


# ---- results -------------------------------------------------------------------------

def show(expr: Expr | None) -> str:
	"""An expression as query text, the way parse() reads it."""
	if expr is None:
		return "(everything)"
	if isinstance(expr, Cmp):
		return f"{expr.column} {expr.op} {expr.value!r}"
	if isinstance(expr, Exists):
		return f"exists({expr.column})"
	if isinstance(expr, Quant):
		return f"{expr.mode}({expr.family}, {show(expr.part)})" + (f" {expr.op} {expr.k}" if expr.mode == "count" else "")
	if isinstance(expr, InSessions):
		return f"session in <{len(expr.keys)} sessions>"
	if isinstance(expr, Not):
		return f"not ({show(expr.part)})"
	joined = f" {'and' if isinstance(expr, And) else 'or'} ".join(
		f"({show(p)})" if isinstance(p, (And, Or)) else show(p) for p in expr.parts)
	return joined


def _size(n: int) -> str:
	for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
		if n >= scale:
			return f"{n / scale:,.1f} {unit}"
	return f"{n} bytes"


@dataclass
class Explanation:
	"""How a query was answered, and what reading its results in full would take."""

	query: str
	version: str
	subjects: int  # in this version
	kept: int  # after the summary ruled out the subjects that can't match
	sources: dict[str, int]  # index part -> subjects answered from it
	rows_checked: int
	matches: int
	match_subjects: int
	kinds: dict[str, int]
	chunks: int  # chunks holding the matched recordings and arrays
	nbytes: int  # their samples, uncompressed
	hours: float  # recordings' total duration

	def __str__(self) -> str:
		ruled_out = self.subjects - self.kept
		sources = " · ".join(f"{name}: {n:,} subject{'s' * (n != 1)}" for name, n in self.sources.items() if n) or "none"
		kinds = ", ".join(f"{n:,} {kind}{'s' * (n != 1)}" for kind, n in sorted(self.kinds.items()))
		return "\n".join([
			f"query     {self.query}",
			f"version   {self.version}",
			f"subjects  {self.subjects:,} -> {self.kept:,} after the summary ({ruled_out:,} ruled out without reading)",
			f"index     {sources}; {self.rows_checked:,} rows checked",
			f"matches   {self.matches:,} item{'s' * (self.matches != 1)} in {self.match_subjects:,} subject"
			f"{'s' * (self.match_subjects != 1)}{f' ({kinds})' if kinds else ''}",
			f"to read   {self.chunks:,} chunk{'s' * (self.chunks != 1)}, {_size(self.nbytes)} uncompressed"
			+ (f", {self.hours:,.1f} h of recording" if self.hours else ""),
		])


class QueryResult:
	"""The items a query matched, in path order.

	``len()``, ``paths`` and ``df`` come straight from the index -- nothing is opened;
	iterating (or indexing) yields the usual lazy views, opened one by one.

	Each part of the result is ``(table, rows, sub, participant)``: rows of one subject's
	index (``sub`` its id, ``participant`` its participant values), or of the packed index
	(``sub`` None: each row's subject is its path's first segment; ``participant`` the
	summary and, per packed row, the summary row of its subject).
	"""

	def __init__(self, parts: "list[tuple[Table, np.ndarray, str | None, Any]]",
				 view_of: "Callable[[str, str, str], Any]", plan: dict[str, Any] | None = None):
		self._parts = parts
		self._view_of = view_of
		self._plan = plan or {}

	def explain(self) -> Explanation:
		"""How this query was answered -- subjects ruled out by the summary, which parts of
		the index answered it -- and what reading every match in full would take. From the
		index alone: nothing is opened."""
		kinds: dict[str, int] = {}
		subjects: set[str] = set()
		chunks = nbytes = 0
		seconds = 0.0
		for table, rows, sub, _ in self._parts:
			paths = table.paths
			subjects.update([sub] if sub is not None else (paths[i].split("/", 1)[0] for i in rows))
			for kind, shape, chunk, size, duration in zip(
					table.values("kind", rows), table.values("shape", rows), table.values("chunks", rows),
					table.num("nbytes")[rows], table.num("duration_s")[rows]):
				kinds[kind] = kinds.get(kind, 0) + 1
				if shape and chunk:
					dims = zip(map(int, str(shape).split("x")), map(int, str(chunk).split("x")))
					chunks += int(np.prod([-(-n // c) for n, c in dims]))
				nbytes += 0 if np.isnan(size) else int(size)
				seconds += 0.0 if np.isnan(duration) else float(duration)
		plan = self._plan
		return Explanation(plan.get("query", ""), plan.get("version", ""), plan.get("subjects", 0),
						   plan.get("kept", 0), plan.get("sources", {}), plan.get("rows_checked", 0),
						   len(self), len(subjects), kinds, chunks, nbytes, seconds / 3600)

	def __len__(self) -> int:
		return sum(len(rows) for _, rows, _, _ in self._parts)

	def __repr__(self) -> str:
		subjects: set[str] = set()
		for table, rows, sub, _ in self._parts:
			subjects.update([sub] if sub is not None else (table.paths[i].split("/", 1)[0] for i in rows))
		return f"<QueryResult {len(self)} item(s) in {len(subjects)} subject(s)>"

	@property
	def paths(self) -> list[str]:
		out: list[str] = []
		for table, rows, _, _ in self._parts:
			paths = table.paths
			out.extend(paths[i] for i in rows)
		return out

	def __iter__(self) -> "Iterator[Any]":
		for table, rows, sub, _ in self._parts:
			paths = table.paths
			for i, kind in zip(rows, table.values("kind", rows)):  # kinds decoded once per part
				path = paths[i]
				yield self._view_of(sub if sub is not None else path.split("/", 1)[0], path, kind)

	def __getitem__(self, position: int) -> Any:
		left = position % len(self) if len(self) else position
		for table, rows, sub, _ in self._parts:
			if left < len(rows):
				i = rows[left]
				path = table.paths[i]
				return self._view_of(sub if sub is not None else path.split("/", 1)[0], path,
									 table.values("kind", np.array([i]))[0])
			left -= len(rows)
		raise IndexError(position)

	@property
	def df(self) -> "pd.DataFrame":
		"""One row per match: path, kind, identifiers, shape, rate, duration, codec,
		``meta.*`` and the subject's ``participant.*`` columns."""
		import pandas as pd
		frames = []
		for table, rows, sub, participant in self._parts:
			data = {}
			for name in table.columns:
				if name.endswith(_TEXT):
					continue
				data[name] = table.values(name, rows)
				if name + _TEXT in table.header["columns"]:  # a packed column held both ways
					data[name] = [t if v is None else v for v, t in zip(data[name], table.values(name + _TEXT, rows))]
			if sub is not None:
				for name, value in participant.items():
					if name.startswith("participant."):
						data[name] = [value] * len(rows)
			else:
				summary, row_subject = participant
				for name in summary.table.columns:
					if name.startswith("participant."):
						data[name] = summary.table.values(name, row_subject[rows])
			frames.append(pd.DataFrame(data))
		if not frames:
			return pd.DataFrame(columns=["path", "kind"])
		frame = pd.concat(frames, ignore_index=True)
		first = [c for c in ("path", "kind", "sub", "ses", "datatype") if c in frame.columns]
		return frame[first + [c for c in frame.columns if c not in first]]
