"""Input paths must work outside the invocation directory."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from aqme.utils import _setup_working_directory, get_files, load_variables, set_destination


@pytest.fixture
def locations(tmp_path, monkeypatch):
    invocation = tmp_path / "run"
    invocation.mkdir()
    external = tmp_path / "external data"
    external.mkdir()
    first = external / "a.sdf"
    first.write_text("fixture")
    (external / "b.sdf").write_text("fixture")
    monkeypatch.chdir(invocation)
    return invocation, external, first


@pytest.mark.parametrize("form", ["string", "path", "list", "tuple"])
def test_existing_absolute_input_is_not_prefixed_with_cwd(locations, form):
    _, _, file = locations
    value = {"string": str(file), "path": file, "list": [str(file)], "tuple": (file,)}[form]
    assert get_files(value) == [file.as_posix()]


def test_absolute_and_relative_globs_expand_deterministically(locations):
    _, external, first = locations
    expected = [first.as_posix(), (external / "b.sdf").as_posix()]
    assert get_files(str(external / "*.sdf")) == expected
    assert get_files("../external data/?.sdf") == expected
    assert get_files([str(first), str(external / "*.sdf")]) == expected


def test_literal_filenames_keep_commas_and_brackets(locations):
    _, external, _ = locations
    file = external / "sample,[1].sdf"
    file.write_text("fixture")
    assert get_files(str(file)) == [file.as_posix()]
    assert get_files(repr([str(file)])) == [file.as_posix()]


def test_legacy_list_input_and_missing_paths(locations):
    invocation, external, first = locations
    assert get_files('[../external data/a.sdf, ../external data/b.sdf]') == [
        first.as_posix(), (external / "b.sdf").as_posix(),
    ]
    assert get_files('missing.sdf') == [(invocation / 'missing.sdf').as_posix()]
    assert get_files(str(external / 'missing*.sdf')) == []
    assert get_files('') == get_files([]) == get_files(None) == []


def test_working_directory_and_isomerization_inputs_preserve_absolute_paths(locations):
    _, external, first = locations
    obj = SimpleNamespace(files=[str(first)], isom_type='csv', isom_inputs=str(external))
    result, error = _setup_working_directory(obj)
    assert not error
    assert result.w_dir_main == external
    assert result.isom_inputs == external
    args = load_variables({'files': [str(first)]}, 'qprep', create_dat=False)
    assert args.w_dir_main == external
    assert args.files == [first.as_posix()]


def test_relative_destination_is_anchored_to_the_invocation_directory(locations, monkeypatch):
    invocation, external, _ = locations
    obj = SimpleNamespace(args=SimpleNamespace(initial_dir=invocation, destination='new results'))
    monkeypatch.chdir(external)
    assert set_destination(obj, 'CMIN') == invocation / 'new results'
    obj.args.destination = str(external / 'absolute output')
    assert set_destination(obj, 'CMIN') == external / 'absolute output'
