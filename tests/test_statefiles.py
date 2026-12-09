import pytest

from snes_gym import statefiles


def test_snes9x_states_live_in_their_own_folder_and_emuhawk_states_where_asked(tmp_path, monkeypatch):
    monkeypatch.delenv(statefiles.BACKEND_ENV, raising=False)
    monkeypatch.setattr(statefiles, "_chosen", "")
    asked = tmp_path / "states" / "ki-01.State"
    assert statefiles.backend() == "emuhawk" and statefiles.stored(asked) == asked
    monkeypatch.setenv(statefiles.BACKEND_ENV, "snes9x")
    assert statefiles.stored(asked) == tmp_path / "states" / "snes9x" / "ki-01.State"
    statefiles.use("emuhawk")
    assert statefiles.stored(asked) == asked
    assert statefiles.stored(asked, "snes9x").parent.name == "snes9x"
    with pytest.raises(ValueError):
        statefiles.use("zsnes")
