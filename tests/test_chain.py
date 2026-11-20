"""Chained selection (repo.select): every chain must give what reading the whole
dataset the slow way gives, through the packed index and subject by subject."""
import mne
import numpy as np
import pytest

from neurozarr import BidsReader, Repo, ValidationError, channel, event, recording, session, subject
from neurozarr.units import Hz, s, uV


@pytest.fixture(scope="module")
def store(tmp_path_factory):
	"""20 subjects; 1-2 sessions each (sessions.tsv: site); tasks rest and go; a
	participants.tsv with "Age" (capital A) and sex; channels.tsv with statuses;
	events.tsv with trial types."""
	root = tmp_path_factory.mktemp("bids")
	(root / "dataset_description.json").write_text('{"Name": "kids", "BIDSVersion": "1.9"}')
	(root / "participants.tsv").write_text("participant_id\tAge\tsex\n" + "".join(
		f"sub-{s:02d}\t{6 + s}\t{'MF'[s % 2]}\n" for s in range(20)))
	for s in range(20):
		sub = f"sub-{s:02d}"
		sessions = ["ses-1", "ses-2"] if s % 3 == 0 else ["ses-1"]
		(root / sub).mkdir()
		(root / sub / f"{sub}_sessions.tsv").write_text("session_id\tsite\n" + "".join(
			f"{ses}\t{'AB'[(s + i) % 2]}\n" for i, ses in enumerate(sessions)))
		for i, ses in enumerate(sessions):
			folder = root / sub / ses / "eeg"
			folder.mkdir(parents=True)
			for task in (["rest", "go"] if (s + i) % 2 else ["rest"]):
				rng = np.random.default_rng(s * 10 + i)
				data = rng.standard_normal((3, 400)) * 1e-5 * (1 + s)
				raw = mne.io.RawArray(data, mne.create_info(["Fz", "Cz", "Pz"], 200.0, "eeg"), verbose=False)
				stem = f"{sub}_{ses}_task-{task}"
				raw.save(folder / f"{stem}_eeg.fif", verbose=False)
				bad = "Cz" if s % 4 == 0 else ("Fz" if s % 5 == 0 and task == "go" else None)
				(folder / f"{stem}_channels.tsv").write_text("name\ttype\tunits\tstatus\n" + "".join(
					f"{n}\tEEG\tV\t{'bad' if n == bad else 'good'}\n" for n in ["Fz", "Cz", "Pz"]))
				kinds = ["go", "stop"] if task == "go" and s % 2 else ["go"]
				(folder / f"{stem}_events.tsv").write_text("onset\tduration\ttrial_type\n" + "".join(
					f"{0.5 + j}\t0.1\t{k}\n" for j, k in enumerate(kinds)))
	path = str(tmp_path_factory.mktemp("store") / "s")
	repo = Repo.init(path)
	repo.add(BidsReader(root))
	repo.commit("import")
	return path


@pytest.fixture(scope="module")
def truth(store):
	"""Everything, read the slow way."""
	repo = Repo.open(store)
	ages = {s: 6 + int(s[4:]) for s in repo.subjects()}
	out = []
	for view in repo.find():
		values, _ = view.data()
		chans = view.channels()
		out.append({"path": view.path, "sub": view.path.split("/")[0], "ses": view.path.split("/")[1],
					"task": view.entities["task"], "age": ages[view.path.split("/")[0]],
					"site": repo.subject(view.path.split("/")[0]).visit(view.path.split("/")[1]).attrs.get("site"),
					"channels": [{"name": n, "status": st, "rms": float(np.sqrt(np.mean(values[i] ** 2)))}
								 for i, (n, st) in enumerate(zip(chans["name"], chans["status"]))],
					"events": list(view.events()["trial_type"])})
	return out


@pytest.fixture(params=[1, 10**6], ids=["packed", "per-subject"])
def repo(request, store, monkeypatch):
	import neurozarr.index as nzindex
	monkeypatch.setattr(nzindex, "PACK_MIN", request.param)
	return Repo.open(store)


def _paths(truth, test):
	return sorted(r["path"] for r in truth if test(r))


def test_chains_match_reading_everything(repo, truth):
	sel = repo.select
	rms = lambda r: [c["rms"] for c in r["channels"]]  # noqa: E731
	bad = lambda r, name=None: any(c["status"] == "bad" and (name is None or c["name"] == name) for c in r["channels"])  # noqa: E731
	cases = {
		"down": (sel.subjects(subject.age < 12).recordings(recording.task == "rest"),
				 lambda r: r["age"] < 12 and r["task"] == "rest"),
		"up": (sel.channels(channel.status == "bad").recordings(), bad),
		"up then down": (sel.events(event.trial_type == "stop").subjects().recordings(task="rest"),
						 lambda r: r["task"] == "rest" and any("stop" in o["events"] for o in truth if o["sub"] == r["sub"])),
		"session attribute": (sel.sessions(session.site == "B").recordings(),
							  lambda r: r["site"] == "B"),
		"session then subject field": (sel.recordings(session.site == "A", subject.sex == "F"),
									   lambda r: r["site"] == "A" and int(r["sub"][4:]) % 2 == 1),
		"same channel": (sel.recordings(channel.any(channel.name == "Cz", channel.status == "bad")),
						 lambda r: bad(r, "Cz")),
		"maybe different channels": (sel.recordings(channel.any(name="Fz") & channel.any(status="bad")), bad),
		"all": (sel.recordings(channel.all(channel.data.rms < 60 * uV)), lambda r: all(x < 60e-6 for x in rms(r))),
		"none": (sel.recordings(event.none(trial_type="stop")), lambda r: "stop" not in r["events"]),
		"count": (sel.subjects(recording.count(recording.task == "rest") >= 2).recordings(),
				  lambda r: sum(o["task"] == "rest" for o in truth if o["sub"] == r["sub"]) >= 2),
		"or across levels": (sel.recordings((subject.age > 20) | channel.any(status="bad")),
							 lambda r: r["age"] > 20 or bad(r)),
		"not": (sel.recordings(~channel.any(status="bad")), lambda r: not bad(r)),
		"like": (sel.recordings(recording.task.like("re*")), lambda r: r["task"] == "rest"),
		"same level twice": (sel.recordings(task="go").recordings(subject.age.between(10, 15)),
							 lambda r: r["task"] == "go" and 10 <= r["age"] <= 15),
	}
	for name, (chain, test) in cases.items():
		assert sorted(chain.ids) == _paths(truth, test), name

	# channels themselves: each condition on one and the same channel, the recording's fields too
	got = sorted(sel.channels(channel.status == "bad", recording.task == "rest").ids)
	want = sorted((r["path"], i) for r in truth for i, c in enumerate(r["channels"])
				  if c["status"] == "bad" and r["task"] == "rest")
	assert got == want
	loud = sorted(sel.channels(channel.data.rms > 100 * uV).ids)
	assert loud == sorted((r["path"], i) for r in truth for i, x in enumerate(rms(r)) if x > 100e-6)
	assert loud == sorted(sel.channels(channel.data.rms > 100e-6).ids)  # a bare number is in volts
	assert len(sel.events(event.trial_type == "stop")) == sum(r["events"].count("stop") for r in truth)


def test_text_conditions_read_the_same(repo):
	sel = repo.select
	pairs = [("subject.age < 12 and recording.task == 'rest'", (subject.age < 12) & (recording.task == "rest")),
			 ("channel.any(channel.name == 'Cz', channel.status == 'bad')",
			  channel.any(channel.name == "Cz", channel.status == "bad")),
			 ("channel.all(channel.data.rms < 60 * uV) or not subject.sex in ['M']",
			  channel.all(channel.data.rms < 60 * uV) | ~subject.sex.isin(["M"])),
			 ("recording.data.sfreq >= 200 * Hz and recording.data.duration > 1 * s",
			  (recording.data.sfreq >= 200 * Hz) & (recording.data.duration > 1 * s))]
	for text, cond in pairs:
		assert sel.recordings(text).ids == sel.recordings(cond).ids, text
	with pytest.raises(ValidationError):
		sel.recordings("__import__('os').system('true')")


def test_original_and_standard_names_and_mistakes(repo):
	sel = repo.select
	assert sel.subjects(subject.Age < 12).ids == sel.subjects(subject.age < 12).ids == sel.subjects(subject.AGE < 12).ids
	assert "'Age' (spelling)" in str(sel.subjects(subject.age < 12).explain())
	with pytest.raises(ValidationError, match="did you mean"):
		sel.subjects(subject.agee < 12)
	with pytest.raises(ValidationError, match="channel.any"):
		sel.recordings(channel.status == "bad")
	with pytest.raises(ValidationError, match="not s"):
		sel.channels(channel.data.rms > 5 * s)
	with pytest.raises(ValidationError, match="measured from the data"):
		sel.recordings(recording.sfreq > 100)
	with pytest.raises(TypeError, match="&"):
		sel.recordings(recording.task == "rest" and subject.age < 12)


def test_results_counts_and_order(repo, truth):
	sel = repo.select
	assert sel.recordings().count(by=recording.task) == {
		"go": sum(r["task"] == "go" for r in truth), "rest": sum(r["task"] == "rest" for r in truth)}
	assert sel.recordings().count(by="subject.sex") == {
		"F": sum(int(r["sub"][4:]) % 2 for r in truth), "M": sum(1 - int(r["sub"][4:]) % 2 for r in truth)}
	assert sel.channels().distinct(channel.status) == ["bad", "good"]
	stats = sel.channels().stats(channel.data.rms)
	every = [c["rms"] for r in truth for c in r["channels"]]
	assert stats["n"] == len(every) and np.isclose(stats["max"], max(every))
	oldest = sel.subjects().sort(subject.age, descending=True).limit(3)
	assert oldest.ids == ["sub-19", "sub-18", "sub-17"]
	assert next(iter(oldest)).sub_id == "sub-19"
	assert sel.recordings(task="go").sort(subject.age).first().path == min(
		(r for r in truth if r["task"] == "go"), key=lambda r: (r["age"], r["path"]))["path"]
	frame = sel.channels(status="bad").df
	assert {"recording", "index", "name", "status", "data.rms"} <= set(frame.columns)
	assert set(sel.subjects().to_df(names="standard").columns) >= {"subject", "age", "sex"}
	child = next(iter(sel.channels(status="bad")))
	assert child["status"] == "bad"
	assert sel.sessions(session.site == "B").ids[0].count("/") == 1


def test_aliases_declared_with_units_and_synonyms(tmp_path):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	info = mne.create_info(["a"], 100.0, "eeg")
	for i, months in enumerate([30, 100, 200]):
		sub = repo.create_subject(f"sub-{i}", {"age_months": months, "age_years": months / 12, "AGE": 1, "Age": 2})
		sub.add_visit("ses-1").add_recording(mne.io.RawArray(np.zeros((1, 50)), info, verbose=False), task="rest")
	repo.commit("one")
	with pytest.raises(ValidationError, match="say which"):  # AGE and Age both set: which is meant?
		Repo.open(repo.target).select.subjects(subject.age < 5)
	writer = Repo.open(store, mode="a")
	writer.aliases.set(subject.age, "age_months", unit="month")
	assert writer.select.subjects(subject.age < 5).ids == ["sub-0"]  # 5 years = 60 months, before commit too
	writer.commit("declare age")
	reader = Repo.open(store)
	assert reader.select.subjects(subject.age < 10).ids == ["sub-0", "sub-1"]
	assert "declared" in str(reader.select.subjects(subject.age < 10).explain())
	assert reader.select.subjects(subject.age_years < 3).ids == ["sub-0"]  # its own name still works


def test_one_version_per_chain(tmp_path):
	store = str(tmp_path / "s")
	repo = Repo.init(store)
	info = mne.create_info(["a"], 100.0, "eeg")
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(
		mne.io.RawArray(np.zeros((1, 50)), info, verbose=False), task="rest")
	first = repo.commit("one")
	chain = Repo.open(store).select.recordings()
	writer = Repo.open(store, mode="a")
	writer.create_subject("sub-2").add_visit("ses-1").add_recording(
		mne.io.RawArray(np.zeros((1, 50)), info, verbose=False), task="rest")
	writer.commit("two")
	assert len(chain) == 1  # pinned when the chain started
	assert len(Repo.open(store).select.recordings()) == 2
	assert len(Repo.open(store).select.at(first).recordings()) == 1


def test_a_value_no_one_has_is_flagged(repo):
	with pytest.warns(UserWarning, match="did you mean 'rest'"):
		chain = repo.select.recordings(recording.task == "rset")
	assert len(chain) == 0
	with pytest.warns(UserWarning, match="did you mean 'bad'"):
		repo.select.channels(channel.status.isin(["bda"]))
	with pytest.warns(UserWarning, match="'F'"):
		repo.select.subjects(subject.sex == "f")
	import warnings
	with warnings.catch_warnings():
		warnings.simplefilter("error")
		repo.select.recordings(recording.task == "rest", session.site == "A")  # real values: quiet
