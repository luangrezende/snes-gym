import json
import urllib.error
import urllib.request

import pytest

from snes_gym import game as g
from snes_gym.live import LiveBoard, OverlayServer, readiness
from tests.conftest import make_raw


def game_with_rival(tmp_path, metrics=None, minimum=1000.0):
    raw = make_raw(live={"min_progress": minimum})
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    game = g.load(path)
    if metrics is not None:
        rival = path.parent / "rival"
        rival.mkdir()
        (rival / "champion.zip").write_bytes(b"modelo")
        (rival / "champion.json").write_text(json.dumps({"version": 2, "metrics": metrics}), encoding="utf-8")
    return game


def test_live_needs_a_rival(tmp_path):
    state = readiness(game_with_rival(tmp_path))
    assert not state.ready and "Rival" in state.reason


def test_live_waits_until_the_rival_reaches_the_minimum(tmp_path):
    state = readiness(game_with_rival(tmp_path, {"finished": False, "progress": 318.0}))
    assert not state.ready
    assert state.reason == "o Rival v2 chega a 318 pixels; a live pede 1000"


@pytest.mark.parametrize(
    "metrics",
    [
        {"finished": False, "progress": 1000.0},
        {"finished": True, "progress": 5.0},
        {"finished": False, "progress": 5.0, "levels": 1},
    ],
)
def test_live_is_ready_at_the_minimum_or_when_the_rival_finishes(tmp_path, metrics):
    assert readiness(game_with_rival(tmp_path, metrics)).ready


def test_negative_minimum_is_refused():
    with pytest.raises(g.GameError, match="min_progress"):
        g.parse(make_raw(live={"min_progress": -1}))


def decision(progress, terms, episode_terms):
    return {
        "episode": 0,
        "step": 7,
        "action_label": "anda",
        "buttons": ["Right"],
        "probs": [{"label": "nada", "p": 0.2}, {"label": "anda", "p": 0.8}],
        "value": 1.5,
        "reward_terms": terms,
        "episode_terms": episode_terms,
        "progress": progress,
    }


def test_board_shows_weights_step_and_episode_per_term(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    board.update(
        frame_png="png", decision=decision(40.0, {"progress": 0.4}, {"progress": 4.0}), rewards=game.rewards
    )
    board.update(frame_png="png", decision=decision(25.0, {}, {"progress": 4.0}), rewards=game.rewards)
    board.end_episode(0, "failed", 25.0)
    _, state = board.snapshot()
    assert state["rewards"] == [
        {
            "id": "progress",
            "label": "progress",
            "kind": "progress",
            "weight": 1.0,
            "enabled": True,
            "step": 0.0,
            "episode": 4.0,
        }
    ]
    assert state["best"] == 40.0 and state["progress"] == 25.0
    assert [p["label"] for p in state["probs"]] == ["anda", "nada"]
    assert state["outcomes"] == [{"episode": 0, "outcome": "failed", "progress": 25, "level": 0}]
    assert state["rival"]["version"] == 2


def at(episode, step, progress, level=None):
    return decision(progress, {}, {}) | {"episode": episode, "step": step, "level": level}


def test_board_publishes_where_the_network_is_looking(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))

    board.update(frame_png="png", attention_png="mapa", decision=at(0, 1, 10.0), rewards=game.rewards)

    assert board.snapshot()[1]["attention"] == "mapa"


def test_board_keeps_where_each_attempt_died_per_level(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    one, two = {"index": 1, "total": 2, "name": "A"}, {"index": 2, "total": 2, "name": "B"}
    board.seed_deaths(
        [
            {"level": one, "outcome": "failed", "progress": 120.0},
            {"level": one, "outcome": "finished", "progress": 900.0},
            {"level": two, "outcome": "failed", "progress": 50.0},
        ]
    )
    board.update(frame_png="png", decision=at(0, 1, 10.0, one), rewards=game.rewards)
    board.end_episode(0, "failed", 300.0)
    assert board.snapshot()[1]["deaths"] == [120.0, 300.0]
    board.update(frame_png="png", decision=at(1, 1, 10.0, two), rewards=game.rewards)
    assert board.snapshot()[1]["deaths"] == [50.0]


def test_board_counts_every_death_in_the_level_beyond_what_the_heat_map_keeps(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    one, two = {"index": 1, "total": 2, "name": "A"}, {"index": 2, "total": 2, "name": "B"}
    board.seed_deaths(
        [{"level": one, "outcome": "failed", "progress": 10.0}] * 250
        + [{"level": one, "outcome": "finished", "progress": 900.0}]
        + [{"level": two, "outcome": "failed", "progress": 5.0}] * 3
    )
    board.update(frame_png="png", decision=at(0, 1, 10.0, one), rewards=game.rewards)
    assert board.snapshot()[1]["level_deaths"] == 250
    assert len(board.snapshot()[1]["deaths"]) == 200

    board.end_episode(0, "failed", 300.0)
    assert board.snapshot()[1]["level_deaths"] == 251

    board.update(frame_png="png", decision=at(1, 1, 10.0, two), rewards=game.rewards)
    assert board.snapshot()[1]["level_deaths"] == 3


def test_episode_rows_reads_the_whole_log_and_skips_a_line_cut_mid_write(tmp_path):
    from snes_gym.live import episode_rows

    log = tmp_path / "episodes.jsonl"
    log.write_text('{"outcome": "failed", "progress": 1}\n' * 6000 + '{"outcome": "fai', encoding="utf-8")
    rows = list(episode_rows(log))
    assert len(rows) == 6000 and rows[0] == {"outcome": "failed", "progress": 1}
    assert list(episode_rows(tmp_path / "nenhum.jsonl")) == []


def test_board_has_no_record_to_compare_before_an_attempt_ends(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    board.update(frame_png="png", decision=at(0, 30, 100.0), rewards=game.rewards)
    assert board.snapshot()[1]["ghost"] is None


def test_board_compares_the_attempt_with_the_record_at_the_same_point(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    second = 60 / game.action_repeat
    for step, progress in ((second, 100.0), (2 * second, 200.0)):
        board.update(frame_png="png", decision=at(0, step, progress), rewards=game.rewards)
    board.end_episode(0, "failed", 200.0)

    board.update(frame_png="png", decision=at(1, 3 * second, 200.0), rewards=game.rewards)
    assert board.snapshot()[1]["ghost"]["delta"] == pytest.approx(1.0, abs=0.01)
    board.update(frame_png="png", decision=at(1, 3.5 * second, 250.0), rewards=game.rewards)
    assert board.snapshot()[1]["ghost"]["delta"] is None
    board.end_episode(1, "failed", 250.0)

    board.update(frame_png="png", decision=at(2, 2 * second, 200.0), rewards=game.rewards)
    assert board.snapshot()[1]["ghost"]["delta"] == pytest.approx(-1.0, abs=0.01)


def test_board_wait_returns_on_new_version(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    version, _ = board.snapshot()
    assert board.wait(version, timeout=0.01)[0] == version
    board.end_episode(0, "", 1.0)
    later, state = board.wait(version, timeout=0.01)
    assert later > version and state["outcomes"][0]["outcome"] == "limite"


@pytest.fixture
def server(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    srv = OverlayServer(board, port=0, fps=50).start()
    yield srv, board
    srv.stop()


def fetch(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.headers.get("Content-Type"), response.read()


def test_server_listens_only_on_loopback(server):
    srv, _ = server
    assert srv.url.startswith("http://127.0.0.1:")


def test_server_serves_page_and_state(server):
    srv, board = server
    status, kind, body = fetch(srv.url)
    assert status == 200 and kind.startswith("text/html") and b"/events" in body
    board.update(frame_png="abc", decision=decision(12.0, {}, {}), rewards=[])
    _, kind, body = fetch(srv.url + "state")
    assert kind == "application/json" and json.loads(body)["frame"] == "abc"


def test_server_streams_state_as_events(server):
    srv, _ = server
    with urllib.request.urlopen(srv.url + "events", timeout=5) as response:
        assert response.headers.get("Content-Type") == "text/event-stream"
        line = response.readline()
    assert line.startswith(b"data: ") and json.loads(line[6:])["game"] == "Teste"


def test_server_refuses_other_paths(server):
    srv, _ = server
    with pytest.raises(urllib.error.HTTPError) as err:
        fetch(srv.url + "../game.json")
    assert err.value.code == 404


def test_learning_shows_each_rival_version_and_the_running_training(tmp_path):
    import os
    import time

    from snes_gym.live import learning_view
    from snes_gym.paths import runs_dir

    game = game_with_rival(tmp_path, {"finished": False, "progress": 3584})
    champion = game.folder / "rival" / "champion.json"
    meta = json.loads(champion.read_text(encoding="utf-8"))
    meta["history"] = [
        {"version": 1, "progress": 318.0},
        {"version": 2, "progress": 3584.0, "finished": False},
    ]
    champion.write_text(json.dumps(meta), encoding="utf-8")
    run = runs_dir() / "test-live2"
    run.mkdir(parents=True)
    (run / "live.json").write_text(
        json.dumps({"timesteps": 400_000, "steps_per_s": 287.2, "roles": ["start", "hotspot"]}),
        encoding="utf-8",
    )
    lines = [json.dumps({"progress": p}) for p in (1000, 2000, 3000)]
    (run / "episodes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    old = runs_dir() / "test-old"
    old.mkdir()
    (old / "live.json").write_text("{}", encoding="utf-8")
    os.utime(old / "live.json", (time.time() - 3600, time.time() - 3600))

    view = learning_view(game)

    assert [v["progress"] for v in view["versions"]] == [318, 3584]
    assert view["training"] == {
        "run": "live2",
        "timesteps": 400_000,
        "steps_per_s": 287.2,
        "episodes": 3,
        "recent_median": 2000,
        "recent_best": 3000,
        "screens": 0,
        "roles": ["start", "hotspot"],
        "personas": [],
        "persona_scores": {},
        "speed": 19.1,
        "next_version_at": None,
    }


def test_learning_sums_training_time_of_every_run_of_the_game(tmp_path):
    import os
    import time

    from snes_gym.live import learning_view
    from snes_gym.paths import runs_dir

    game = game_with_rival(tmp_path, {"finished": False, "progress": 3584})
    now = time.time()
    for name, started, last in (("test-a", now - 7200, now - 3600), ("test-b", now - 600, now)):
        run = runs_dir() / name
        run.mkdir(parents=True)
        (run / "meta.json").write_text(json.dumps({"started": started}), encoding="utf-8")
        (run / "episodes.jsonl").write_text(json.dumps({"progress": 100}) + "\n", encoding="utf-8")
        os.utime(run / "episodes.jsonl", (last, last))
    (runs_dir() / "test-sem-meta").mkdir()
    (runs_dir() / "test-sem-meta" / "episodes.jsonl").write_text("", encoding="utf-8")
    (runs_dir() / "outro-c").mkdir()
    (runs_dir() / "outro-c" / "meta.json").write_text(json.dumps({"started": now - 9000}), encoding="utf-8")

    clock = learning_view(game)["time"]

    assert abs(clock["seconds"] - 4200) < 2
    assert abs(clock["at"] - now) < 5


def test_training_from_scratch_restarts_the_time_and_the_curve_of_the_live(tmp_path):
    import os
    import time

    from snes_gym.live import learning_view
    from snes_gym.paths import runs_dir

    game = game_with_rival(tmp_path)
    now = time.time()
    runs = (
        ("test-antigo", now - 9000, now - 8000, None, 500),
        ("test-zero", now - 1000, now - 400, None, 10),
        ("test-zero-b", now - 300, now, "test-zero/model.zip", 30),
    )
    for name, started, last, resumed, progress in runs:
        run = runs_dir() / name
        run.mkdir(parents=True)
        (run / "meta.json").write_text(
            json.dumps({"started": started, "resumed_from": resumed}), encoding="utf-8"
        )
        (run / "episodes.jsonl").write_text(json.dumps({"progress": progress}) + "\n", encoding="utf-8")
        os.utime(run / "episodes.jsonl", (last, last))

    view = learning_view(game)

    assert abs(view["time"]["seconds"] - 900) < 2
    assert view["curve"] == {"points": [10, 30], "episodes": 2, "unit": "progress"}


def test_resuming_from_an_older_model_drops_the_abandoned_branch_from_the_curve(tmp_path):
    from snes_gym.live import learning_view
    from snes_gym.paths import runs_dir

    game = game_with_rival(tmp_path)
    runs = (
        ("test-zero", 1.0, None, 10),
        ("test-a", 2.0, "test-zero/model.zip", 20),
        ("test-ramo", 3.0, "test-a/model.zip", 90),
        ("test-volta", 4.0, "test-a/checkpoints/model_100_steps.zip", 30),
    )
    for name, started, resumed, progress in runs:
        run = runs_dir() / name
        run.mkdir(parents=True)
        (run / "meta.json").write_text(
            json.dumps({"started": started, "resumed_from": resumed}), encoding="utf-8"
        )
        (run / "episodes.jsonl").write_text(json.dumps({"progress": progress}) + "\n", encoding="utf-8")

    assert learning_view(game)["curve"] == {"points": [10, 20, 30], "episodes": 3, "unit": "progress"}


def test_with_a_campaign_the_curve_measures_how_far_into_the_game_attempts_from_a_level_start_got(tmp_path):
    from snes_gym import campaign
    from snes_gym.live import learning_view
    from snes_gym.paths import runs_dir

    raw = make_raw(
        campaign={
            "levels": [{"name": "Um", "states": ["um.State"]}, {"name": "Dois", "states": ["dois.State"]}]
        }
    )
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    game = g.load(path)
    game.states_dir.mkdir(parents=True, exist_ok=True)
    g.write_json_atomic(
        game.states_dir / campaign.REGISTRY, {"dois-auto1000.State": {"level": 1, "at": 1000}}
    )
    run = runs_dir() / "test-zero"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"started": 1.0, "resumed_from": None}), encoding="utf-8")
    rows = [
        {"start": "um", "outcome": "failed", "progress": 2500},
        {"start": "um", "outcome": "finished", "progress": 5000},
        {"start": "dois-auto1000", "outcome": "failed", "progress": 1000},
        {"start": "dois", "outcome": "failed", "progress": 1000},
    ]
    (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    assert learning_view(game)["curve"] == {"points": [0.5, 1.0, 1.2], "episodes": 4, "unit": "fase"}


def test_with_a_shuffled_order_the_learning_curve_is_the_share_of_fights_won(tmp_path):
    from snes_gym.live import learning_view
    from snes_gym.paths import runs_dir

    raw = make_raw(
        signals=[{"name": "x", "address": "0x10", "kind": "u16le"}, {"name": "who", "address": 32}],
        campaign={
            "levels": [
                {"name": "Um", "states": ["um.State"], "when": "who == 0"},
                {"name": "Dois", "states": ["dois.State"], "when": "who == 1"},
            ]
        },
    )
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    game = g.load(path)
    run = runs_dir() / "test-zero"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"started": 1.0, "resumed_from": None}), encoding="utf-8")
    outcomes = ["failed", "failed", "finished", "failed", "finished", "finished"]
    rows = [{"start": "dois", "outcome": o, "progress": 10} for o in outcomes]
    (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    curve = learning_view(game)["curve"]
    assert curve["unit"] == "vitorias" and curve["episodes"] == 6
    assert curve["points"] == [0.0, 0.0, 100.0, 0.0, 100.0, 100.0]


def test_phase_length_is_the_median_arrival_of_attempts_that_finished_from_its_start(tmp_path):
    from snes_gym.live import phase_lengths
    from snes_gym.paths import runs_dir

    raw = make_raw(
        campaign={
            "levels": [
                {"name": "Um", "states": ["um.State", "um-meio.State"]},
                {"name": "Dois", "states": ["dois.State"]},
            ]
        }
    )
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    game = g.load(path)
    rows = [
        {"start": "um", "outcome": "finished", "progress": 5000},
        {"start": "um", "outcome": "finished", "progress": 5040},
        {"start": "um", "outcome": "finished", "progress": 5200},
        {"start": "um", "outcome": "failed", "progress": 9000},
        {"start": "um-meio", "outcome": "finished", "progress": 2500},
        {"start": "dois", "outcome": "failed", "progress": 800},
    ]
    run = runs_dir() / "test-fases"
    run.mkdir(parents=True)
    (run / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    assert phase_lengths(game) == {1: 5040.0}


def test_phase_nobody_finished_from_its_start_takes_the_length_from_its_recorded_starts(tmp_path):
    from snes_gym import campaign
    from snes_gym.live import phase_lengths
    from snes_gym.paths import runs_dir

    raw = make_raw(
        campaign={
            "levels": [{"name": "Um", "states": ["um.State"]}, {"name": "Dois", "states": ["dois.State"]}]
        }
    )
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    game = g.load(path)
    game.states_dir.mkdir(parents=True, exist_ok=True)
    known = {"dois-auto1600.State": {"level": 1, "at": 1600}, "dois-auto7200.State": {"level": 1, "at": 7200}}
    g.write_json_atomic(game.states_dir / campaign.REGISTRY, known)
    rows = [
        {"start": "dois-auto1600", "outcome": "finished", "progress": 6400},
        {"start": "dois-auto7200", "outcome": "finished", "progress": 800},
        {"start": "dois-auto7200", "outcome": "failed", "progress": 9000},
    ]
    run = runs_dir() / "test-checkpoints"
    run.mkdir(parents=True)
    (run / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    assert phase_lengths(game) == {2: 8000.0}


def _three_levels(tmp_path, rows):
    from snes_gym.paths import runs_dir

    raw = make_raw(
        campaign={
            "levels": [
                {"name": "Um", "states": ["um.State"]},
                {"name": "Dois", "states": ["dois.State"]},
                {"name": "Tres", "states": ["tres.State"]},
            ]
        }
    )
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    run = runs_dir() / "test-tamanhos"
    run.mkdir(parents=True)
    (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return g.load(path)


def test_live_shows_a_level_nobody_finished_in_percent_by_the_mean_of_the_known_lengths(tmp_path):
    from snes_gym.live import learning_view

    game = _three_levels(
        tmp_path,
        [
            {"start": "um", "outcome": "finished", "progress": 4000},
            {"start": "dois", "outcome": "finished", "progress": 8000},
            {"start": "tres", "outcome": "failed", "progress": 1800},
        ],
    )

    assert learning_view(game)["lengths"] == {"1": 4000, "2": 8000, "3": 6000}


def test_level_nobody_finished_never_looks_shorter_than_the_furthest_attempt_from_its_start(tmp_path):
    from snes_gym.campaign import level_lengths

    game = _three_levels(
        tmp_path,
        [
            {"start": "um", "outcome": "finished", "progress": 4000},
            {"start": "tres", "outcome": "failed", "progress": 9000},
        ],
    )

    assert level_lengths(game) == {1: 4000.0, 2: 4000.0, 3: 9000.0}


def test_board_counts_the_phases_won_in_the_live(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    board.end_episode(0, "finished", 5000.0)
    board.end_episode(1, "failed", 300.0)
    board.end_episode(2, "finished", 4000.0)

    assert board.snapshot()[1]["won"] == 2


def test_learning_has_no_training_when_nothing_runs(tmp_path):
    from snes_gym.live import learning_view

    game = game_with_rival(tmp_path, {"finished": False, "progress": 3584})

    assert learning_view(game)["training"] is None


def test_server_streams_every_frame_as_video(server):
    srv, board = server
    board.push_video(b"png-1")
    with urllib.request.urlopen(srv.url + "video", timeout=5) as response:
        assert response.headers.get("Content-Type").startswith("multipart/x-mixed-replace")
        assert response.readline().strip() == b"--quadro"
        assert response.readline().strip() == b"Content-Type: image/png"
        assert response.readline().strip() == b"Content-Length: 5"
        response.readline()
        assert response.read(5) == b"png-1"
    assert board.snapshot()[1]["video"] is True


def test_server_streams_every_emulator_of_the_running_training_side_by_side(server):
    import cv2
    import numpy as np

    from snes_gym.live.server import GAP, TILE
    from snes_gym.training.screens import ScreenWriter

    srv, _ = server
    writer = ScreenWriter("test")
    try:
        writer.write([np.full((224, 256, 3), shade, np.uint8) for shade in (10, 90, 170, 250)])
        with urllib.request.urlopen(srv.url + "treino", timeout=5) as response:
            assert response.headers.get("Content-Type").startswith("multipart/x-mixed-replace")
            assert response.readline().strip() == b"--quadro"
            assert response.readline().strip() == b"Content-Type: image/jpeg"
            size = int(response.readline().split(b":")[1])
            response.readline()
            jpeg = response.read(size)
    finally:
        writer.close()
    strip = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    width, height = TILE
    assert strip.shape == (height, 4 * width + 3 * GAP, 3)
    middle = height // 2
    shades = [int(strip[middle, i * (width + GAP) + width // 2, 0]) for i in range(4)]
    assert all(abs(got - want) <= 3 for got, want in zip(shades, [10, 90, 170, 250], strict=True))
    assert int(strip[middle, width + GAP // 2, 0]) <= 16


def test_server_streams_only_the_emulators_the_overlay_shows(server):
    import cv2
    import numpy as np

    from snes_gym.live.server import GAP, STRIP_TILES, TILE
    from snes_gym.training.screens import ScreenWriter

    srv, _ = server
    writer = ScreenWriter("test")
    try:
        writer.write([np.full((224, 256, 3), 30 * i, np.uint8) for i in range(8)])
        with urllib.request.urlopen(srv.url + "treino", timeout=5) as response:
            for _ in range(2):
                response.readline()
            size = int(response.readline().split(b":")[1])
            response.readline()
            jpeg = response.read(size)
    finally:
        writer.close()
    strip = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    width, height = TILE
    assert strip.shape == (height, STRIP_TILES * width + (STRIP_TILES - 1) * GAP, 3)


def test_only_the_live_emulator_asks_the_bridge_for_sound(tmp_path):
    from pathlib import Path

    from snes_gym.bridge.launcher import EmuHawkInstance

    def userdata(sound):
        args = EmuHawkInstance(Path("EmuHawk.exe"), None, tmp_path, sound=sound).command(1, "mmf", None)
        return next(a for a in args if a.startswith("--userdata="))

    assert userdata(True).endswith(";sound:1")
    assert userdata(False).endswith(";sound:0")


def test_points_gained_and_lost_add_up_step_by_step_even_when_a_term_nets_out(tmp_path):
    from snes_gym.live.board import FightPoints

    game = game_with_rival(tmp_path)
    board = LiveBoard(game, readiness(game))
    fight = FightPoints()
    for step in ({"approach": 2.0, "hit": 5.0}, {"approach": -2.0, "hurt": -3.0}):
        fight.add(step)
    assert (fight.gained, fight.lost) == (7.0, -5.0)
    board.update(frame_png="", decision={"progress": 0.0, "probs": []} | fight.view(), rewards=game.rewards)
    view = board.snapshot()[1]
    assert (view["episode_gained"], view["episode_lost"]) == (7.0, -5.0)


def test_live_announces_what_changed_in_the_rewards_while_it_plays(tmp_path):
    from dataclasses import replace

    game = game_with_rival(tmp_path)
    board = LiveBoard(game, readiness(game))
    decision = {"progress": 0.0, "probs": []}
    board.update(frame_png="", decision=decision, rewards=game.rewards)
    assert board.snapshot()[1]["change"] is None
    first = game.rewards[0]
    changed = [
        replace(first, weight=first.weight * 2),
        g.RewardTerm(id="novo", label="Novo", kind="step", weight=3),
    ]
    board.update(frame_png="", decision=decision, rewards=changed)
    change = board.snapshot()[1]["change"]
    assert change["seq"] == 1
    assert change["items"][0] == {
        "kind": "peso",
        "label": first.label or first.id,
        "old": first.weight,
        "new": first.weight * 2,
    }
    assert change["items"][1] == {"kind": "nova", "label": "Novo", "new": 3}
    board.update(frame_png="", decision=decision, rewards=changed)
    assert board.snapshot()[1]["change"]["seq"] == 1


def test_a_penalty_on_lost_life_is_announced_with_the_sign_of_its_effect(tmp_path):
    from dataclasses import replace

    game = game_with_rival(tmp_path)
    board = LiveBoard(game, readiness(game))
    decision = {"progress": 0.0, "probs": []}
    hurt = g.RewardTerm(id="hurt", label="Golpe sofrido", kind="delta", value="hp", clip="loss", weight=0.5)
    board.update(frame_png="", decision=decision, rewards=[hurt])
    board.update(frame_png="", decision=decision, rewards=[replace(hurt, weight=0.6)])
    assert board.snapshot()[1]["change"]["items"] == [
        {"kind": "peso", "label": "Golpe sofrido", "old": -0.5, "new": -0.6}
    ]


def test_live_announces_a_rule_change_that_keeps_the_weight(tmp_path):
    from dataclasses import replace

    game = game_with_rival(tmp_path)
    board = LiveBoard(game, readiness(game))
    decision = {"progress": 0.0, "probs": []}
    board.update(frame_png="", decision=decision, rewards=game.rewards)
    first = game.rewards[0]
    board.update(frame_png="", decision=decision, rewards=[replace(first, when="x > 1"), *game.rewards[1:]])
    assert board.snapshot()[1]["change"]["items"] == [{"kind": "regra", "label": first.label or first.id}]


def test_reward_changes_seen_by_the_live_reach_its_log(tmp_path):
    from dataclasses import replace

    game = game_with_rival(tmp_path)
    board = LiveBoard(game, readiness(game))
    seen = []
    board.on_change = seen.append
    decision = {"progress": 0.0, "probs": []}
    board.update(frame_png="", decision=decision, rewards=game.rewards)
    board.update(frame_png="", decision=decision, rewards=[replace(game.rewards[0], enabled=False)])
    assert seen == [[{"kind": "desligada", "label": game.rewards[0].label or game.rewards[0].id}]]


def test_pause_screen_is_standalone_and_shares_the_overlay_controller():
    import re
    from importlib import resources

    live = resources.files("snes_gym.live")
    pause = live.joinpath("pause.html").read_text(encoding="utf-8")
    overlay = live.joinpath("overlay.html").read_text(encoding="utf-8")
    block = re.compile(r"<!-- pad:begin -->(.*?)<!-- pad:end -->", re.S)

    assert block.search(pause).group(1) == block.search(overlay).group(1) != ""
    assert "127.0.0.1" not in pause and "/events" not in pause and "/state" not in pause


def test_the_live_emulator_runs_from_its_own_copy_kept_in_step_with_emuhawk(tmp_path):
    from snes_gym.bridge.launcher import LIVE_EXE, live_executable

    emuhawk = tmp_path / "EmuHawk.exe"
    emuhawk.write_bytes(b"v1")
    (tmp_path / "EmuHawk.exe.config").write_text("cfg", encoding="utf-8")

    live = live_executable(emuhawk)
    assert live == tmp_path / LIVE_EXE and live.read_bytes() == b"v1"
    assert (tmp_path / f"{LIVE_EXE}.config").read_text(encoding="utf-8") == "cfg"

    emuhawk.write_bytes(b"versao-2")
    assert live_executable(emuhawk).read_bytes() == b"versao-2"


def _campaign_run(tmp_path, rows, checkpoints):
    import os

    from snes_gym.paths import runs_dir

    raw = make_raw(
        campaign={
            "levels": [{"name": "Um", "states": ["um.State"]}, {"name": "Dois", "states": ["dois.State"]}]
        }
    )
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    game = g.load(path)
    run = runs_dir() / "test-zero"
    (run / "checkpoints").mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"started": 1.0, "resumed_from": None}), encoding="utf-8")
    (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for steps in checkpoints:
        model = run / "checkpoints" / f"model_{steps}_steps.zip"
        model.write_bytes(b"modelo")
        os.utime(model, (1, 1))
    return game, run


def test_the_best_version_is_the_checkpoint_whose_attempts_got_furthest_not_the_newest(tmp_path):
    from snes_gym.training.rival import best_checkpoint

    rows = [
        {"timesteps": 150, "start": "dois", "outcome": "failed", "progress": 2500},
        {"timesteps": 250, "start": "um", "outcome": "finished", "progress": 5000},
        {"timesteps": 350, "start": "um", "outcome": "failed", "progress": 2500},
    ]
    game, run = _campaign_run(tmp_path, rows, [100, 200, 300])

    best = best_checkpoint(game, min_attempts=1)

    assert best is not None
    assert best.model == run / "checkpoints" / "model_100_steps.zip"
    assert (best.steps, best.reach, best.unit) == (100, 1.5, "fase")


def test_a_version_with_too_few_attempts_is_not_judged_yet(tmp_path):
    from snes_gym.training.rival import best_checkpoint

    rows = [
        {"timesteps": 150, "start": "um", "outcome": "finished", "progress": 5000},
        {"timesteps": 160, "start": "um", "outcome": "failed", "progress": 2500},
        {"timesteps": 250, "start": "dois", "outcome": "failed", "progress": 4000},
    ]
    game, run = _campaign_run(tmp_path, rows, [100, 200])

    assert best_checkpoint(game, min_attempts=2).model.name == "model_100_steps.zip"


def test_attempts_of_a_resumed_training_do_not_count_for_the_checkpoints_of_the_previous_one(tmp_path):
    import os

    from snes_gym.paths import runs_dir
    from snes_gym.training.rival import best_checkpoint

    rows = [
        {"timesteps": 150, "start": "um", "outcome": "failed", "progress": 2500},
        {"timesteps": 160, "start": "um", "outcome": "failed", "progress": 2600},
    ]
    game, run = _campaign_run(
        tmp_path, rows + [{"timesteps": 10, "start": "um", "outcome": "finished", "progress": 5000}], [100]
    )
    later = runs_dir() / "test-zero-b"
    (later / "checkpoints").mkdir(parents=True)
    (later / "meta.json").write_text(
        json.dumps({"started": 2.0, "resumed_from": "test-zero/model.zip"}), encoding="utf-8"
    )
    resumed = [
        {"timesteps": 170, "start": "dois", "outcome": "failed", "progress": 4000},
        {"timesteps": 260, "start": "dois", "outcome": "failed", "progress": 1000},
        {"timesteps": 270, "start": "dois", "outcome": "failed", "progress": 1000},
    ]
    (later / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in resumed), encoding="utf-8")
    model = later / "checkpoints" / "model_250_steps.zip"
    model.write_bytes(b"modelo")
    os.utime(model, (1, 1))

    best = best_checkpoint(game, min_attempts=2)

    assert best.model == model and best.reach == 1.2


def _measured_since(tmp_path, when):
    path = tmp_path / "games" / "test" / "game.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["campaign"]["measured_since"] = when
    path.write_text(json.dumps(raw), encoding="utf-8")
    return g.load(path)


def test_attempts_before_measured_since_do_not_choose_the_best_version(tmp_path):
    from datetime import datetime

    from snes_gym.training.rival import best_checkpoint

    cut = datetime(2026, 12, 2, 18, 37).timestamp()
    rows = [
        {"t": cut - 60, "timesteps": 150, "start": "dois", "outcome": "timeout", "progress": 4900},
        {"t": cut + 60, "timesteps": 250, "start": "um", "outcome": "failed", "progress": 2500},
    ]
    _campaign_run(tmp_path, rows, [100, 200])
    game = _measured_since(tmp_path, "2026-12-02T18:37")

    best = best_checkpoint(game, min_attempts=1)

    assert best is not None and best.model.name == "model_200_steps.zip"


def test_attempts_before_measured_since_do_not_stretch_a_level_nobody_finished(tmp_path):
    from datetime import datetime

    from snes_gym.campaign import level_lengths

    cut = datetime(2026, 12, 2, 18, 37).timestamp()
    rows = [
        {"t": cut - 60, "start": "um", "outcome": "finished", "progress": 4000},
        {"t": cut - 60, "start": "dois", "outcome": "timeout", "progress": 9000},
        {"t": cut + 60, "start": "dois", "outcome": "failed", "progress": 1500},
    ]
    _campaign_run(tmp_path, rows, [])
    game = _measured_since(tmp_path, "2026-12-02T18:37")

    assert level_lengths(game) == {1: 4000.0, 2: 4000.0}


def test_measured_since_must_be_an_iso_date():
    with pytest.raises(g.GameError, match="measured_since"):
        g.parse(
            make_raw(campaign={"levels": [{"name": "Um", "states": ["um.State"]}], "measured_since": "ontem"})
        )


def test_owner_notice_shows_the_text_once_and_clears_when_the_file_goes_away(tmp_path):
    from snes_gym.live.notice import NoticeFile

    path = tmp_path / "aviso.txt"
    notice = NoticeFile(path)
    assert notice.poll() == ""
    assert notice.poll() is None

    path.write_text("  tô ajustando a IA que só morre \n", encoding="utf-8")
    assert notice.poll() == "tô ajustando a IA que só morre"
    assert notice.poll() is None

    path.unlink()
    assert notice.poll() == ""


def test_owner_notice_stays_on_one_short_line(tmp_path):
    from snes_gym.live.notice import MAX_NOTICE, NoticeFile

    path = tmp_path / "aviso.txt"
    path.write_text("primeira linha\nsegunda   linha " + "x" * 300, encoding="utf-8")

    text = NoticeFile(path).poll()

    assert text.startswith("primeira linha segunda linha x")
    assert len(text) == MAX_NOTICE


def test_board_publishes_the_owner_notice(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))

    board.set_notice("volto já")

    assert board.snapshot()[1]["notice"] == "volto já"


def _run_with_checkpoints(tmp_path, every, envs, saved):
    import json

    run = tmp_path / "dkc-run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "meta.json").write_text(
        json.dumps({"config": {"checkpoint_every": every, "envs": envs}}), encoding="utf-8"
    )
    import os

    for item in saved:
        steps, mtime = item if isinstance(item, tuple) else (item, 1000.0)
        path = run / "checkpoints" / f"model_{steps}_steps.zip"
        path.write_bytes(b"")
        os.utime(path, (mtime, mtime))
    return run


def test_next_version_comes_one_save_interval_after_the_last_checkpoint(tmp_path):
    from snes_gym.training.rival import next_version_at

    run = _run_with_checkpoints(tmp_path, 50_000, 8, [5_022_360, 5_072_360])

    assert next_version_at(run, 5_102_360, 400.0, measured_at=1000.0) == 1000.0 + 20_000 / 400.0


def test_next_version_follows_the_real_time_between_the_last_two_saves(tmp_path):
    from snes_gym.training.rival import next_version_at

    run = _run_with_checkpoints(tmp_path, 50_000, 8, [(5_241_352, 1000.0), (5_291_352, 1145.0)])

    for timesteps, speed, measured_at in [(5_300_000, 245.8, 1150.0), (5_330_000, 350.0, 1240.0)]:
        assert next_version_at(run, timesteps, speed, measured_at=measured_at) == 1290.0


def test_next_version_counts_from_the_reading_not_from_when_it_is_asked(tmp_path):
    from snes_gym.training.rival import next_version_at

    run = _run_with_checkpoints(tmp_path, 50_000, 8, [100_000])

    assert next_version_at(run, 130_000, 400.0, measured_at=500.0) == 500.0 + 20_000 / 400.0


def test_next_version_skips_saves_the_reading_already_passed(tmp_path):
    from snes_gym.training.rival import next_version_at

    run = _run_with_checkpoints(tmp_path, 50_000, 8, [100_000])

    assert next_version_at(run, 160_000, 400.0, measured_at=0.0) == 40_000 / 400.0


def test_next_version_is_unknown_without_a_checkpoint_or_speed(tmp_path):
    from snes_gym.training.rival import next_version_at

    assert (
        next_version_at(_run_with_checkpoints(tmp_path / "a", 50_000, 8, []), 10, 400.0, measured_at=0.0)
        is None
    )
    assert (
        next_version_at(_run_with_checkpoints(tmp_path / "b", 50_000, 8, [100]), 10, 0.0, measured_at=0.0)
        is None
    )


def test_subscriber_goal_reads_how_many_and_the_target():
    from snes_gym.live.notice import parse_goal

    assert parse_goal("12 20") == {"have": 12, "goal": 20}
    assert parse_goal("") is None
    assert parse_goal("doze") is None
    assert parse_goal("12 0") is None


def test_board_publishes_the_subscriber_goal(tmp_path):
    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))

    board.set_goal("12 20")
    assert board.snapshot()[1]["goal"] == {"have": 12, "goal": 20}

    board.set_goal("")
    assert board.snapshot()[1]["goal"] is None


def test_live_goal_writes_the_goal_and_clears_it_without_numbers():
    from snes_gym.cli import main
    from snes_gym.paths import data_home

    path = data_home() / "live" / "dkc" / "meta.txt"

    assert main(["live-goal", "dkc", "12", "20"]) == 0
    assert path.read_text(encoding="utf-8") == "12 20"

    assert main(["live-goal", "dkc"]) == 0
    assert not path.exists()


def test_live_say_writes_the_notice_and_clears_it_without_text():
    from snes_gym.cli import main
    from snes_gym.paths import data_home

    path = data_home() / "live" / "dkc" / "aviso.txt"

    assert main(["live-say", "dkc", "tô", "ajustando", "a IA"]) == 0
    assert path.read_text(encoding="utf-8") == "tô ajustando a IA"

    assert main(["live-say", "dkc"]) == 0
    assert not path.exists()


def _fake_training(game, outcomes, roles, personas=None):
    from snes_gym.paths import runs_dir

    run = runs_dir() / f"{game.id}-treino"
    run.mkdir(parents=True)
    live = {
        "timesteps": 4096,
        "steps_per_s": 500.0,
        "screens": len(roles),
        "roles": roles,
        "personas": personas,
    }
    (run / "live.json").write_text(json.dumps(live), encoding="utf-8")
    lines = [json.dumps({"outcome": o, "progress": 100.0 * i}) for i, o in enumerate(outcomes)]
    (run / "episodes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_training_grid_keeps_every_emulator_at_its_own_size_four_per_row():
    import numpy as np

    from snes_gym.training.screens import grid

    frames = np.stack([np.full((224, 256, 3), 30 * i, np.uint8) for i in range(8)])
    out = grid(frames, cols=4, gap=6)
    assert out.shape == (2 * 224 + 6, 4 * 256 + 3 * 6, 3)
    assert out[224 + 6, 2 * (256 + 6), 0] == 30 * 6 and out[0, 256, 0] == 0


def test_training_view_without_training_says_nothing_is_running(tmp_path):
    from snes_gym.live.training_view import view_state

    assert view_state(game_with_rival(tmp_path))["running"] is False


def test_training_view_sums_up_how_the_recent_attempts_ended(tmp_path):
    from snes_gym.live.training_view import view_state

    game = game_with_rival(tmp_path)
    hunter = {"id": "cacador", "label": "Caçador", "color": "#ff5a64"}
    _fake_training(game, ["failed", "failed", "timeout", "finished"], ["hotspot", "start"], [None, hunter])
    state = view_state(game)
    assert state["running"] and state["episodes"] == 4 and state["roles"] == ["hotspot", "start"]
    assert state["personas"] == [None, hunter]
    assert (state["died"], state["stuck"], state["won"]) == (50, 25, 25)


def test_training_view_serves_its_page_state_and_the_grid_of_all_emulators(tmp_path):
    import cv2
    import numpy as np

    from snes_gym.live.training_view import GAP, TrainingView
    from snes_gym.training.screens import ScreenWriter

    game = game_with_rival(tmp_path)
    _fake_training(game, ["failed"], ["mix"] * 6)
    view = TrainingView(game, port=0).start()
    writer = ScreenWriter(game.id)
    try:
        assert b"/grade" in fetch(view.url)[2]
        assert json.loads(fetch(view.url + "state")[2])["running"] is True
        writer.write([np.full((224, 256, 3), 20 * i, np.uint8) for i in range(6)])
        with urllib.request.urlopen(view.url + "grade", timeout=5) as response:
            for _ in range(2):
                response.readline()
            size = int(response.readline().split(b":")[1])
            response.readline()
            jpeg = response.read(size)
    finally:
        writer.close()
        view.stop()
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (2 * 224 + GAP, 4 * 256 + 3 * GAP, 3)


def test_training_view_shows_the_current_speed_not_the_average_since_the_start(tmp_path):
    from snes_gym.live.training_view import view_state
    from snes_gym.paths import runs_dir

    game = game_with_rival(tmp_path)
    _fake_training(game, ["failed"], ["mix"])
    updates = [{"t": 100.0 + 10 * i, "timesteps": 4096 * i} for i in range(20)]
    (runs_dir() / f"{game.id}-treino" / "updates.jsonl").write_text(
        "\n".join(json.dumps(u) for u in updates), encoding="utf-8"
    )
    assert view_state(game)["steps_per_s"] == 409.6


def test_live_emulator_runs_above_the_hidden_training_ones(monkeypatch):
    from snes_gym.bridge import launcher

    monkeypatch.setattr(launcher.sys, "platform", "win32")
    assert launcher.priority_flags(live=True, hidden=False) == launcher.ABOVE_NORMAL_PRIORITY
    assert launcher.priority_flags(live=False, hidden=True) == launcher.BELOW_NORMAL_PRIORITY
    assert launcher.priority_flags(live=False, hidden=False) == 0


def test_tally_counts_the_day_with_the_streak_and_who_beat_it_most():
    from snes_gym.live.board import Tally

    tally = Tally(since=100.0)
    tally.add("failed", "Orchid", 50.0)
    for outcome, level in [
        ("finished", "Jago"),
        ("failed", "Orchid"),
        ("truncated", "Orchid"),
        ("failed", "Thunder"),
        ("failed", "Orchid"),
    ]:
        tally.add(outcome, level, 200.0)
    view = tally.view()
    assert (view["wins"], view["losses"]) == (1, 3)
    assert view["streak"] == {"kind": "loss", "count": 3}
    assert view["hardest"] == {"name": "Orchid", "losses": 2}
    assert Tally(since=0.0).view()["hardest"] is None


def test_board_seeds_the_tally_from_todays_live_fights(tmp_path):
    import time

    game = game_with_rival(tmp_path, {"finished": True, "progress": 10.0})
    board = LiveBoard(game, readiness(game))
    jago = {"index": 1, "total": 2, "name": "Jago"}
    now = time.time()
    board.seed_deaths(
        [{"level": jago, "outcome": "failed", "progress": 1.0, "t": now - 3 * 86400}]
        + [{"level": jago, "outcome": "finished", "progress": 9.0, "t": now}] * 2
    )
    assert board.snapshot()[1]["tally"]["wins"] == 2
    assert board.snapshot()[1]["tally"]["losses"] == 0
    board.end_episode(0, "failed", 3.0)
    assert board.snapshot()[1]["tally"]["streak"] == {"kind": "loss", "count": 1}
