import json
import random

import mne
import numpy as np
import pytest

from neurozarr import Repo
from neurozarr.index import Summary, Table, build_subject, build_summary, encode, stats_of, digest
from neurozarr.query import mask, parse, prune
from neurozarr.readers import BidsReader


def _raw(seed, n_ch=2, sfreq=100.0):
	data = np.random.default_rng(seed).standard_normal((n_ch, 300)) * 1e-5
	return mne.io.RawArray(data, mne.create_info(n_ch, sfreq, "eeg"), verbose=False)


# ---- the blob ------------------------------------------------------------------------

def test_blob_round_trip():
	rows = [{"path": "b", "kind": "recording", "sfreq": 250.0, "run": "01", "meta.flag": True},
			{"path": "a", "kind": "table", "n_columns": 3},
			{"path": "c", "kind": "recording", "sfreq": 1000, "meta.flag": False, "meta.note": "x"}]
	table = Table.decode(encode(rows, {"extra": 1}))
	assert table.paths == ["a", "b", "c"] and table.header["extra"] == 1
	assert table.values("sfreq") == [None, 250.0, 1000.0]
	assert table.values("run") == [None, "01", None]  # text stays text: run-01 stays "01"
	assert table.values("meta.flag") == [None, "true", "false"]
	assert table.find("b") == 1 and table.find("zz") is None
	assert table.row(0) == {"path": "a", "kind": "table", "n_columns": 3.0}
	assert Table.decode(encode([])).n == 0
	with pytest.raises(ValueError):
		Table.decode(b"not a blob")


# ---- pruning never drops a match ---------------------------------------------------------

def test_prune_and_mask_agree_with_brute_force():
	rng = random.Random(0)
	tasks, datatypes = ["rest", "go", "nogo", "sleep"], ["eeg", "ieeg", "beh"]
	subjects = {}
	for s in range(12):
		rows = []
		for i in range(rng.randint(0, 15)):
			row = {"path": f"sub-{s:02d}/ses-1/x/i{i}", "kind": rng.choice(["recording", "table"]),
				   "sub": f"sub-{s:02d}", "task": rng.choice(tasks), "datatype": rng.choice(datatypes)}
			if rng.random() < 0.8:
				row["sfreq"] = float(rng.choice([128, 250, 256, 500, 1000]))
			rows.append(row)
		blob = encode(rows, {"sub": f"sub-{s:02d}", "snapshot": "S", "sessions": ["ses-1"],
							 "attrs": {"age": rng.randint(5, 70)}, "session_attrs": {}})
		subjects[f"sub-{s:02d}"] = blob
	summary = Summary(Table.decode(build_summary([stats_of(Table.decode(b), digest(b)) for b in subjects.values()])))
	queries = ["task == 'rest'", "sfreq >= 500", "sfreq < 200 and task in ('go', 'nogo')", "not task == 'rest'",
			   "datatype == 'ieeg' or sfreq == 256", "exists(sfreq)", "participant.age < 30 and kind == 'recording'",
			   "task != 'sleep'", "sfreq > 10000", "task == 'missing'", "sub == 'sub-03'", "task > 'n'"]
	for text in queries:
		expr = parse(text)
		keep = prune(expr, summary)
		for i, sub in enumerate(summary.subjects):
			table = Table.decode(subjects[sub])
			subject = summary.table.row(i)
			hits = mask(expr, table, subject)
			brute = [_matches(text, {**row, "participant.age": table.header["attrs"]["age"]}) for row in table.rows()]
			assert list(hits) == brute, (text, sub)
			if any(brute):
				assert keep[i], f"{text!r} pruned {sub}, which has a match"


def _matches(text, row):
	"""The same semantics in plain Python: a missing value never matches a comparison."""
	class Row(dict):
		def __missing__(self, key):
			return _MISSING
	names = Row({k.replace(".", "__"): v for k, v in row.items()})
	expr = text.replace("participant.age", "participant__age").replace("exists(sfreq)", "(sfreq is not _MISSING)")
	return bool(eval(expr, {"_MISSING": _MISSING}, names))


class _Missing:
	def _no(self, *_):
		return False
	__eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _no
	__hash__ = object.__hash__


_MISSING = _Missing()


# ---- the index follows every kind of change ---------------------------------------------

def _rows_now(repo):
	"""What a full rebuild of every subject would produce, versus what the store holds."""
	repo = Repo.open(repo.target)
	for sub in repo.subjects():
		stored = {r["path"]: r for r in repo._subject_table(sub).rows()}
		fresh = {r["path"]: r for r in Table.decode(build_subject(repo.root_of(sub), sub).finish("S")).rows()}
		assert stored == fresh, sub
	return repo


def test_incremental_index_equals_a_full_rebuild(tmp_path, tiny_bids):
	store = str(tmp_path / "store")
	repo = Repo.init(store)
	repo.add(tiny_bids)
	repo.commit("import")
	_rows_now(repo)

	v = repo.subject("sub-01").visit("ses-1")
	v.add_recording(_raw(1), task="extra")                                 # add
	v.add_recording(_raw(2, n_ch=3), task="extra", existing="replace")     # replace
	repo.commit("edit")
	_rows_now(repo)
	repo.get("sub-01/ses-1/ieeg/task-extra").set_attrs({"Manufacturer": "Acme"})  # metadata only
	repo.commit("describe")
	assert _rows_now(repo)._subject_table("sub-01").values("meta.Manufacturer").count("Acme") == 1
	repo.mv("sub-01/ses-1/ieeg/task-extra", "task-renamed")                # mv
	repo.subject("sub-02").add_visit("ses-2").add_recording(_raw(3), task="new")  # a new session
	repo.commit("move + new session")
	_rows_now(repo)
	repo.rm("sub-03", recursive=True)                                      # rm subject
	repo.rm("sub-02/ses-2", recursive=True)                                # rm session
	dropped = repo.commit("removals")
	assert _rows_now(repo).subjects() == ["sub-01", "sub-02"]
	assert Repo.open(store)._subject_table("sub-02").header["sessions"] == ["ses-1"]

	repo.revert(dropped)                                                   # revert
	assert _rows_now(repo).subjects() == ["sub-01", "sub-02", "sub-03"]
	repo.switch("side", create=True)
	repo.subject("sub-02").visit("ses-1").add_recording(_raw(4), task="side")
	repo.commit("side work")
	repo.switch("main")
	repo.subject("sub-02").visit("ses-1").add_recording(_raw(5), task="main")
	repo.commit("main work")
	repo.merge("side")                                                     # merge (item-level)
	assert {"task-side", "task-main"} <= {p.rsplit("/", 1)[-1] for p in _rows_now(repo).query(sub="sub-02").paths}
	repo.reset_hard("main~2")                                              # reset --hard
	_rows_now(repo)


def test_parallel_add_is_indexed(tmp_path, tiny_bids):
	store = str(tmp_path / "store")
	repo = Repo.init(store)
	repo.add(BidsReader(tiny_bids), workers=2)
	repo.commit("parallel")
	assert len(_rows_now(repo).query(kind="recording")) == 3


# ---- querying -------------------------------------------------------------------------

def test_query(tmp_path, tiny_bids):
	store = str(tmp_path / "store")
	repo = Repo.init(store)
	repo.add(tiny_bids)
	repo.subject("sub-02").visit("ses-1").add_recording(_raw(9, n_ch=5, sfreq=1000.0), task="fast")
	first = repo.commit("import")
	repo = Repo.open(store)

	assert len(repo.query()) == 4
	fast = repo.query("sfreq >= 500")
	assert fast.paths == ["sub-02/ses-1/ieeg/task-fast"]
	assert repo.query(sfreq__ge=500, kind="recording").paths == fast.paths
	assert repo.query("participant.age < 31").paths == ["sub-01/ses-1/eeg/task-rest"]   # participants.tsv: 30, 31, 32
	assert repo.query(participant__age__ge=31, task="rest").paths == ["sub-02/ses-1/eeg/task-rest", "sub-03/ses-1/eeg/task-rest"]
	assert len(repo.query("exists(meta.PowerLineFrequency)")) == 0
	frame = repo.query(datatype="eeg").df
	assert list(frame["path"]) == [f"sub-0{i}/ses-1/eeg/task-rest" for i in (1, 2, 3)]
	assert set(frame["sfreq"]) == {200.0} and set(frame["n_channels"]) == {3.0} and "participant.age" in frame
	view = repo.get("sub-02/ses-1/ieeg/task-fast")
	assert view.data()[0].shape == (5, 300)
	with pytest.raises(KeyError):
		repo.get("sub-02/ses-1/ieeg/nope")
	assert [v.path for v in repo.query(task="fast")] == ["sub-02/ses-1/ieeg/task-fast"]

	writable = Repo.open(store, mode="a")
	writable.rm("sub-02", recursive=True)
	writable.commit("drop sub-02")
	now = Repo.open(store)
	assert len(now.query()) == 2 and len(now.query(version=first)) == 4      # any version
	assert len(now.query(version="main~1")) == 4 and now.subjects(version=first[:8]) == ["sub-01", "sub-02", "sub-03"]
	assert [d["recordings"] for d in now.describe()] == [1, 1]


def test_cli_query(tmp_path, tiny_bids, capsys):
	from neurozarr import cli
	store = str(tmp_path / "store")
	repo = Repo.init(store)
	repo.add(tiny_bids)
	repo.commit("import")
	assert cli.main(["-C", store, "query", "participant.age >= 31", "--count"]) == 0
	assert capsys.readouterr().out.strip() == "2"
	assert cli.main(["-C", store, "query", "--where", "sub=sub-01", "--json", "--columns", "sfreq"]) == 0
	assert json.loads(capsys.readouterr().out) == [{"path": "sub-01/ses-1/eeg/task-rest", "sfreq": 200.0}]


def test_migrate_from_schema_2(tmp_path, tiny_bids):
	"""A schema-2 store (JSON catalog, no index) is upgraded by one walk per subject."""
	from neurozarr.writer import Writer
	store = str(tmp_path / "store")
	repo = Repo.init(store)
	repo.add(tiny_bids)
	repo.commit("import")
	expected = sorted(Repo.open(store).query().paths)

	# turn it back into schema 2: catalog attr, no index
	dataset = repo._icechunk_repo("_dataset")
	session = dataset.writable_session("main")
	writer = Writer(session, None, "_dataset")
	manifest = dict(writer.root.attrs.asdict()["_neurozarr"], schema_version=2, catalog={})
	writer.root.attrs.put({**writer.root.attrs.asdict(), "_neurozarr": manifest})
	writer.drop("_index")
	session.commit("as schema 2")
	with pytest.raises(Exception, match="needs migration"):
		Repo.open(store)

	result = Repo._for_migration(store).migrate()
	assert result["changed"] and result["schema_version"] == 3
	assert sorted(Repo.open(store).query().paths) == expected
	assert Repo._for_migration(store).migrate()["changed"] is False


# ---- the summary is spliced, not rebuilt ------------------------------------------------

def test_updated_summary_equals_a_full_rebuild():
	rng = random.Random(1)

	def subject(s, salt):
		rows = [{"path": f"sub-{s:02d}/ses-1/x/i{i}", "kind": "recording", "sub": f"sub-{s:02d}",
				 "task": rng.choice(["rest", "go"]) if salt else "rest", "sfreq": float(rng.choice([250, 500])),
				 "meta.id": f"{s}-{i}-{salt}"} for i in range(rng.randint(1, 6))]
		if salt == 2:
			rows[0]["sfreq"] = "n/a"  # a column turning categorical on one side
		blob = encode(rows, {"sub": f"sub-{s:02d}", "snapshot": f"S{salt}", "sessions": ["ses-1"],
							 "attrs": {"age": s + salt}, "session_attrs": {}})
		return stats_of(Table.decode(blob), digest(blob))

	import neurozarr.index as nzindex
	stats = {f"sub-{s:02d}": subject(s, 0) for s in range(8)}
	previous = Summary(Table.decode(build_summary(list(stats.values()))))
	changed = {"sub-01": subject(1, 1), "sub-05": None, "sub-09": subject(9, 2)}
	old_limit, nzindex._EXACT_VALUES = nzindex._EXACT_VALUES, 20  # meta.id outgrows exact sets in the merge
	try:
		spliced = Table.decode(nzindex.update_summary(previous, changed))
		stats.update({k: v for k, v in changed.items() if v is not None})
		del stats["sub-05"]
		rebuilt = Table.decode(build_summary(list(stats.values())))
	finally:
		nzindex._EXACT_VALUES = old_limit
	assert spliced.paths == rebuilt.paths == sorted(stats)
	assert spliced.rows() == rebuilt.rows()
	for name, spec in rebuilt.header["sets"].items():
		assert spliced.header["sets"][name] == spec, name
		key = f"{'set' if 'values' in spec else 'bloom'}:{name}"
		assert np.array_equal(spliced.buffer(key), rebuilt.buffer(key)), name


def test_path_queries_prune_by_subject(tmp_path, tiny_bids):
	repo = Repo.init(str(tmp_path / "s"))
	repo.add(tiny_bids)
	repo.commit("import")
	path = repo.query().paths[0]
	assert repo.query(f"path == {path!r}").paths == [path]
	assert "path" not in repo._summary().table.header["sets"]


# ---- the packed index ---------------------------------------------------------------------

def test_packed_index_gives_each_subject_its_own_rows():
	from neurozarr.index import Slice, pack
	rng = random.Random(2)

	def subject(sub, salt=0):
		rows = []
		for i in range(rng.randint(0, 5)):
			row = {"path": f"{sub}/ses-1/x/i{i}", "kind": "recording", "sub": sub, "task": rng.choice(["a", "b"]),
				   "sfreq": float(rng.choice([100, 250]))}
			row["meta.x"] = rng.choice([1, 5, 9]) if sub.endswith("0") else rng.choice(["n/a", "7"])  # numeric here, text there
			rows.append(row)
		return Table.decode(encode(rows, {"sub": sub, "snapshot": f"S{salt}", "sessions": ["ses-1"],
										  "attrs": {}, "session_attrs": {}}))

	tables = {sub: subject(sub) for sub in ["sub-1", "sub-1-a", "sub-10", "sub-2", "sub-3", "sub-20"]}
	packed = Table.decode(pack(None, tables)[0])
	changed = {"sub-10": subject("sub-10", 1), "sub-2": None, "sub-6": subject("sub-6", 1)}
	packed = Table.decode(pack(packed, changed)[0])
	tables.update({k: v for k, v in changed.items() if v is not None})
	del tables["sub-2"]
	assert set(packed.packed_subjects()) == set(tables)
	for text in ["meta.x > 2", "meta.x == 'n/a'", "task == 'a' and sfreq >= 250", "exists(meta.x)", None]:
		expr = parse(text)
		for sub, table in tables.items():
			piece = Slice(packed, sub)
			assert piece.rows() == table.rows(), sub
			assert list(mask(expr, piece)) == list(mask(expr, table)), (text, sub)

	# a blob packed before the spans became arrays (all of it in the JSON header) reads the same
	import json, struct
	from neurozarr.index import _MAGIC
	header = {k: v for k, v in packed.header.items() if k != "subject_ids"}
	header["buffers"] = {k: v for k, v in header["buffers"].items() if not k.startswith("subject_")}
	header["subjects"] = packed.packed_subjects()
	head = json.dumps(header).encode()
	old = Table.decode(_MAGIC + struct.pack("<Q", len(head)) + head + bytes(packed._body))
	assert [list(x) for x in old.subject_spans()] == [list(x) for x in packed.subject_spans()]
	for sub in tables:
		assert Slice(old, sub).rows() == Slice(packed, sub).rows()


def test_wide_queries_read_the_packed_index(tmp_path, tiny_bids, monkeypatch):
	import neurozarr.index as nzindex
	monkeypatch.setattr(nzindex, "PACK_MIN", 1)  # tiny_bids has 3 subjects
	repo = Repo.init(str(tmp_path / "s"))
	repo.add(tiny_bids)
	repo.commit("import")
	everything = repo.query().df

	def reads(store):
		monkeypatch.setattr(nzindex, "CACHE", nzindex._Cache())
		fetched = []
		real = Repo._blob
		monkeypatch.setattr(Repo, "_blob", lambda self, name, *a, **kw: (fetched.append(name), real(self, name, *a, **kw))[1])
		reader = Repo.open(store)
		frame = reader.query().df
		monkeypatch.setattr(Repo, "_blob", real)
		return sorted(fetched), frame

	fetched, frame = reads(repo.target)
	assert fetched == ["_packed", "_summary"]
	assert frame.equals(everything)

	writer = Repo.open(repo.target, mode="a")  # one subject changes: not enough to repack
	writer.subject("sub-02").visit("ses-1").add_recording(_raw(4), task="later")
	writer.commit("one more")
	fetched, frame = reads(repo.target)
	assert fetched == ["_delta", "_packed", "_summary"]  # the changed subject comes from the delta
	assert "sub-02/ses-1/ieeg/task-later" in list(frame["path"])
	monkeypatch.setattr(nzindex, "PACK_MIN", 10**6)
	assert frame.equals(Repo.open(repo.target).query().df)  # same answer without the packed index
	monkeypatch.setattr(nzindex, "PACK_MIN", 1)

	from neurozarr.validate import inspect_store
	assert not [i for i in inspect_store(repo.target).issues if "packed" in i.code]


def test_revert_of_a_replaced_recording_keeps_the_index_exact(tmp_path, tiny_bids):
	repo = Repo.init(str(tmp_path / "s"))
	repo.add(tiny_bids)
	repo.commit("import")
	path = repo.query(kind="recording").paths[0]
	sub, ses = path.split("/")[:2]
	task = repo.get(path).entities["task"]
	repo.subject(sub).visit(ses).add_recording(_raw(9), existing="replace", task=task)
	edited = repo.commit("replace one recording")
	repo.revert(edited)
	assert path in repo.query(kind="recording").paths
	_rows_now(repo)  # every subject's stored index equals a fresh walk of its tree


def test_one_pass_over_the_packed_index_answers_as_each_subject_would(tmp_path, monkeypatch):
	"""The packed index is masked in one pass over every row; the answer must equal the
	per-subject one -- with a column numeric in some subjects and text in others,
	participant values of both kinds, a subject changed since packing, and staged changes."""
	import neurozarr.index as nzindex
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	for s in range(20):
		sub = repo.create_subject(f"sub-{s:02d}", {"age": 5 + s, "group": "a" if s % 3 else "b",
												   "score": s if s % 4 else f"x{s}"})
		visit = sub.add_visit("ses-1")
		for task in ("rest", "go") if s % 2 else ("rest",):
			gain = s / 2 if s % 5 else f"g{s}"  # numeric in most subjects, text in some
			visit.add_recording(_raw(s, sfreq=100.0 + 50 * (s % 3)), {"gain": gain, "site": "S" + str(s % 4)},
								task=task)
	repo.commit("all")
	repo = Repo.open(store, mode="a")  # one subject changes after packing: read from its own index
	repo.subject("sub-07").visit("ses-1").add_recording(_raw(99), {"gain": "late"}, task="extra")
	repo.commit("one more")
	writer = Repo.open(store, mode="a")  # and one staged change, seen with include_staged
	writer.subject("sub-11").visit("ses-1").add_recording(_raw(98), {"gain": 3.5}, task="staged")

	queries = [
		dict(), dict(kind="recording"), dict(task="rest"), dict(expression="sfreq >= 150"),
		dict(expression="meta.gain > 2"), dict(expression="meta.gain == 'g10'"), dict(expression="meta.gain < 'h'"),
		dict(expression="exists(meta.gain) and not meta.gain in (1.5, 'g5')"),
		dict(expression="participant.age < 12 or participant.group == 'b'"),
		dict(expression="participant.score >= 8"), dict(expression="participant.score == 'x4'"),
		dict(expression="task != 'rest' and meta.site in ('S1', 'S3')"),
		dict(expression="sub == 'sub-07'"), dict(expression="meta.missing == 1"),
	]
	for staged in (False, True):
		reader = writer if staged else Repo.open(store)
		for q in queries:
			monkeypatch.setattr(nzindex, "PACK_MIN", 1)
			one_pass = reader.query(include_staged=staged, **q)
			paths, frame = one_pass.paths, one_pass.df
			if not q:  # a wide query: from the packed index, sub-07 (changed since packing) from its delta
				assert set(reader._summary().table.header["packed"]["delta"]["subjects"]) == {"sub-07"}
				assert len({id(table) for table, _, _, _ in one_pass._parts}) == (3 if staged else 2)
			monkeypatch.setattr(nzindex, "PACK_MIN", 10**6)
			each = reader.query(include_staged=staged, **q)
			assert paths == each.paths, q
			assert [v.path for v in one_pass] == paths
			assert frame.astype(object).where(frame.notna(), None).equals(
				each.df.astype(object).where(each.df.notna(), None).reindex(columns=frame.columns)), q
	assert "sub-11/ses-1/ieeg/task-staged" in writer.query(include_staged=True).paths


def test_the_delta_follows_every_commit_until_a_repack(tmp_path, monkeypatch):
	"""Subjects changed since the packed index was written live in the delta: joining it,
	changing again, being removed -- each commit's answer equals the per-subject one, and
	inspect_store finds the delta consistent. Enough changes repack and empty it."""
	import neurozarr.index as nzindex
	from neurozarr.validate import inspect_store
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	for s in range(20):
		repo.create_subject(f"sub-{s:02d}", {"age": s}).add_visit("ses-1").add_recording(_raw(s), task="rest")
	repo.commit("all")

	def check(expected_delta):
		reader = Repo.open(store)
		info = reader._summary().table.header["packed"]
		assert set((info.get("delta") or {}).get("subjects", {})) == expected_delta
		for q in (dict(), dict(task="later"), dict(expression="participant.age > 10")):
			monkeypatch.setattr(nzindex, "PACK_MIN", 1)
			one_pass = reader.query(**q).paths
			monkeypatch.setattr(nzindex, "PACK_MIN", 10**6)
			assert one_pass == Repo.open(store).query(**q).paths, q
			monkeypatch.setattr(nzindex, "PACK_MIN", 16)
		assert not [i for i in inspect_store(store).issues if "packed" in i.code]

	def change(*subs, task="later"):
		writer = Repo.open(store, mode="a")
		for sub in subs:
			writer.subject(sub).visit("ses-1").add_recording(_raw(len(sub)), task=task, existing="replace")
		writer.commit(f"change {subs}")

	change("sub-03")
	check({"sub-03"})
	change("sub-05")
	check({"sub-03", "sub-05"})
	change("sub-03", task="again")  # changed again: its delta entry is replaced
	check({"sub-03", "sub-05"})
	writer = Repo.open(store, mode="a")
	writer.rm("sub-05", recursive=True)
	writer.commit("drop sub-05")
	check({"sub-03"})
	change(*[f"sub-{s:02d}" for s in range(1, 19)])  # more than PACK_MIN changed: repacked, no delta
	check(set())


def test_explain_says_how_a_query_was_answered_and_what_it_would_read(tmp_path):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	for s in range(20):
		repo.create_subject(f"sub-{s:02d}", {"age": s}).add_visit("ses-1").add_recording(_raw(s, n_ch=3), task="rest")
	repo.commit("all")
	reader = Repo.open(store)
	found = reader.find(task="rest")
	assert len(found) == 20 and [v.path for v in found] == found.paths  # find() is a QueryResult now
	wide = found.explain()
	assert (wide.subjects, wide.kept, wide.matches, wide.match_subjects) == (20, 20, 20, 20)
	assert wide.sources["packed index"] == 20 and wide.rows_checked == 20
	assert wide.kinds == {"recording": 20} and wide.chunks == 20 and wide.nbytes == 20 * 3 * 300 * 4
	one = reader.query("participant.age == 3").explain()  # the summary rules out 19 subjects unread
	assert (one.kept, one.sources["own index"], one.match_subjects) == (1, 1, 1)
	none = reader.find(task="nothing").explain()
	assert (none.kept, none.rows_checked, none.matches, none.chunks) == (0, 0, 0, 0)
	assert "19 ruled out" in str(one) and "query" in str(none)


def test_select_style_names_are_refused_with_a_hint():
	# they parsed, named no column, and silently matched nothing
	from neurozarr.errors import ValidationError
	with pytest.raises(ValidationError, match="'participant.age'"):
		parse("subject.age < 12")
	with pytest.raises(ValidationError, match="'task'"):
		parse("recording.task == 'rest'")
	parse("participant.age < 12 and col('recording.task') == 'rest'")  # explicit names still work
