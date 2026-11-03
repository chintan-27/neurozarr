"""A commit killed partway: the store must stay readable *and* writable.

Each test stages a change, makes commit fail at one point -- standing in for the
process being killed there -- abandons that Repo as a dead process would, and opens
the store again. Local stores, with the staging area in a temporary state folder, since
the staging area on disk is what an interrupted commit leaves behind.
"""

import numpy as np
import pytest

from neurozarr import Repo
from neurozarr import state


class Killed(BaseException):
	"""Raised where the process "dies"; BaseException, so nothing on the way catches it."""


@pytest.fixture
def local(tmp_path, monkeypatch, raw):
	monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
	path = tmp_path / "store"
	repo = Repo.init(path)
	repo.create_subject("sub-1").add_visit("ses-1").add_recording(raw, task="A")
	repo.commit("first")
	return path


def _stage_second_recording(path, raw):
	repo = Repo.open(path, mode="a")
	repo.subject("sub-1").visit("ses-1").add_recording(raw, task="B")
	return repo


def _has_b(path):
	return any(r.entities.get("task") == "B" for r in Repo.open(path).subject("sub-1").recordings())


def _die_at(monkeypatch, owner, name):
	monkeypatch.setattr(owner, name, lambda *a, **k: (_ for _ in ()).throw(Killed()))


def test_killed_after_the_subject_commits_before_it_is_journaled(local, raw, monkeypatch):
	"""The subject's commit landed; the staging area still holds its fork. The retry must
	recognise its own commit (not report a conflict with itself) and publish it."""
	repo = _stage_second_recording(local, raw)
	with monkeypatch.context() as m:
		_die_at(m, state.LocalState, "mark_committed")
		with pytest.raises(Killed):
			repo.commit("second")
	versions = len(Repo.open(local).log())
	assert not _has_b(local)  # not published: readers still see the first version

	retry = Repo.open(local, mode="a")
	assert retry.commit("second") is not None
	assert _has_b(local) and len(Repo.open(local).log()) == versions + 1


def test_killed_after_the_journal_before_publishing(local, raw, monkeypatch):
	repo = _stage_second_recording(local, raw)
	with monkeypatch.context() as m:
		_die_at(m, Repo, "_publish_subject_snapshots")
		with pytest.raises(Killed):
			repo.commit("second")
	assert not _has_b(local)

	retry = Repo.open(local, mode="a")
	assert "sub-1" in retry.status()["interrupted_commit"]
	retry.commit("second, finished")
	assert _has_b(local) and "interrupted_commit" not in Repo.open(local, mode="a").status()


def test_reset_abandons_an_interrupted_commit(local, raw, monkeypatch):
	"""After reset, the subject is back at what the dataset pins, so the next commit does
	not publish the abandoned change along with its own."""
	repo = _stage_second_recording(local, raw)
	with monkeypatch.context() as m:
		_die_at(m, Repo, "_publish_subject_snapshots")
		with pytest.raises(Killed):
			repo.commit("second")

	retry = Repo.open(local, mode="a")
	retry.reset()
	retry.subject("sub-1").visit("ses-1").add_recording(raw, task="C")
	retry.commit("third instead")
	tasks = {r.entities.get("task") for r in Repo.open(local).subject("sub-1").recordings()}
	assert tasks == {"A", "C"}


def test_killed_after_publishing_before_the_staging_area_is_cleared(local, raw, monkeypatch):
	"""The version is published; only the staging area is stale. Reopening must not
	publish it again or report anything staged."""
	repo = _stage_second_recording(local, raw)
	with monkeypatch.context() as m:
		_die_at(m, state.LocalState, "clear")
		with pytest.raises(Killed):
			repo.commit("second")
	assert _has_b(local)
	versions = len(Repo.open(local).log())

	retry = Repo.open(local, mode="a")
	assert retry.status()["staged"] == {} and "interrupted_commit" not in retry.status()
	assert retry.commit("nothing to do") is None
	assert len(Repo.open(local).log()) == versions


def test_a_correction_survives_a_kill_and_a_retry(local, raw, monkeypatch):
	"""The case the crash benchmark hit: a sample correction, killed after its subject
	committed; the user runs the same correction again."""
	def correct(repo):
		rec = repo.subject("sub-1").visit("ses-1").recording(task="A")
		values, _ = rec.data(start=0, stop=10)
		rec.write(values[:, ::-1].copy(), start=0)
		return values[:, ::-1]

	with monkeypatch.context() as m:
		_die_at(m, state.LocalState, "mark_committed")
		with pytest.raises(Killed):
			repo = Repo.open(local, mode="a")
			correct(repo)
			repo.commit("fix")
	retry = Repo.open(local, mode="a")
	expected = correct(retry)
	retry.commit("fix, again")
	got, _ = Repo.open(local).subject("sub-1").visit("ses-1").recording(task="A").data(start=0, stop=10)
	assert np.allclose(got, expected)
