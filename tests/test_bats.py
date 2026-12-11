import re
from pathlib import Path

import pytest

from agents.ppo.train import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
TRAINING_BATS = sorted(p.name for p in ROOT.glob("entrenar_*.bat"))
FAIL = " || (pause & exit /b 1)"
HEADER = [
    "@echo off",
    'cd /d "%~dp0"',
    "set PYTHONUTF8=1",
    r"call scripts\buscar_python.bat",
    "if not defined PY (pause & exit /b 1)",
    '"%PY%" -m pytest -q' + FAIL,
]
STEP = re.compile(r'^(?:if exist \S+ )?if not exist (\S+) "%PY%" (.+)$')


def _lines(name: str) -> list[str]:
    raw = (ROOT / name).read_bytes()
    assert raw.isascii(), name
    assert raw.endswith(b"\r\n") and raw.count(b"\n") == raw.count(b"\r\n"), name
    return raw.decode("ascii").split("\r\n")[:-1]


def _expand(text: str, names: dict[str, str]) -> str:
    for _ in range(3):
        text = re.sub(r"%(\w+)%", lambda m: names.get(m.group(1), m.group(0)), text)
    return text.replace("\\", "/")


def _steps(name: str) -> list[tuple[str, str]]:
    names, steps = {}, []
    for line in _lines(name):
        if line.startswith("set ") and "=" in line:
            key, _, value = line[4:].partition("=")
            names[key] = value
        match = STEP.match(line)
        if match:
            steps.append((_expand(match.group(1), names), _expand(match.group(2).removesuffix(FAIL), names)))
    return steps


def test_every_bat_is_ascii_with_windows_line_endings():
    for path in ROOT.glob("**/*.bat"):
        _lines(path.relative_to(ROOT).as_posix())


@pytest.mark.parametrize("name", TRAINING_BATS)
def test_training_bats_follow_the_bat_rules(name):
    lines = _lines(name)
    assert lines[:6] == HEADER
    titles = [re.match(r"title (\d+)/(\d+) ", line) for line in lines if re.match(r"title \d+/\d+ ", line)]
    total = int(titles[0].group(2))
    assert [int(t.group(1)) for t in titles] == list(range(1, total + 1))
    assert all(int(t.group(2)) == total for t in titles)
    for line in lines[6:]:
        if '"%PY%"' in line:
            assert STEP.match(line) and line.endswith(FAIL), line
    awake = [re.search(r"mantener_despierta\.bat --hasta (\S+) ", line) for line in lines if line.startswith("start ")]
    assert len(awake) == 1 and awake[0] and "/min cmd /c " in next(line for line in lines if line.startswith("start "))
    assert "set DESPIERTA=1" in lines[: lines.index(next(line for line in lines if line.startswith("start ")))]
    assert lines[-3] == f"echo listo> {awake[0].group(1)}"
    assert lines[-2].startswith("title ") and lines[-1] == "pause"


@pytest.mark.parametrize("name", TRAINING_BATS)
def test_training_bats_skip_each_training_once_its_last_checkpoint_exists(name):
    for result, command in _steps(name):
        for path in re.findall(r"(configs/[\w.]+|scripts/\w+\.py)", command):
            assert (ROOT / path).exists(), path
        if command.startswith("scripts/train_ppo.py"):
            cfg = TrainConfig.from_yaml(ROOT / re.search(r"--config (\S+)", command).group(1))
            assert result == f"{cfg.out_dir}/iter_{cfg.iterations:06d}.pt"
        if command.startswith("scripts/train_seeds.py"):
            cfg = TrainConfig.from_yaml(ROOT / re.search(r"--config (\S+)", command).group(1))
            out = re.search(r"--out (\S+)", command)
            template = out.group(1) if out else cfg.out_dir
            if "{seed}" not in template:
                template += "/seed_{seed}"
            last = max(int(s) for s in re.search(r"--seeds ([\d ]+)", command).group(1).split())
            assert result == template.replace("{seed}", str(last)) + f"/iter_{cfg.iterations:06d}.pt"


def test_keep_awake_closes_by_itself_when_a_training_bat_opens_it():
    lines = _lines("mantener_despierta.bat")
    assert "if not defined PY set PY=python" in lines
    assert lines[-1] == "if not defined DESPIERTA pause"


def test_every_training_config_has_a_bat_that_trains_it():
    trained = set()
    for name in TRAINING_BATS:
        for _, command in _steps(name):
            if command.startswith(("scripts/train_ppo.py", "scripts/train_seeds.py")):
                trained.add(re.search(r"--config configs/(\S+)", command).group(1))
    configs = {p.name for p in (ROOT / "configs").glob("*.yaml")} - {"ppo_cpu.yaml"}
    assert configs == trained


def test_keep_awake_writes_its_heartbeat_next_to_the_file_it_waits_for():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mantener_despierta", ROOT / "scripts" / "mantener_despierta.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.heartbeat(Path("runs") / "listo_principales.txt", None) == Path("runs") / "despierta.txt"
    assert module.heartbeat(Path("runs") / "listo.txt", "otra/latido.txt") == Path("otra/latido.txt")
