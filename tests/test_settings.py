import json

import plasticparcels as pp
import plasticparcels.utils as utils


def test_settings():
    settings = pp.load_settings('tests/test_data/test_settings.json')
    assert settings is not None


def test_load_settings_resolves_release_map_paths(tmp_path, monkeypatch):
    project = tmp_path / "project"
    workdir = tmp_path / "work"
    home = tmp_path / "home"
    for directory in (project, workdir, home):
        directory.mkdir()
    (workdir / "local.csv").touch()
    (project / "local.csv").touch()
    (project / "shared.csv").touch()
    monkeypatch.chdir(workdir)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(utils, "__file__", str(project / "plasticparcels" / "utils.py"))

    config = tmp_path / "settings.json"
    config.write_text(json.dumps({
        "release_maps": {
            "local": "local.csv",
            "project": "shared.csv",
            "missing": "missing.csv",
            "absolute": str(tmp_path / "absolute.csv"),
            "home": "~/home.csv",
        },
        "other": "unchanged",
    }))

    settings = pp.load_settings(config)

    assert settings["release_maps"] == {
        "local": str(workdir / "local.csv"),
        "project": str(project / "shared.csv"),
        "missing": str(project / "missing.csv"),
        "absolute": str(tmp_path / "absolute.csv"),
        "home": str(home / "home.csv"),
    }
    assert settings["other"] == "unchanged"


def test_load_settings_without_release_maps(tmp_path):
    config = tmp_path / "settings.json"
    config.write_text('{"other": "unchanged"}')

    assert pp.load_settings(config) == {"other": "unchanged"}
