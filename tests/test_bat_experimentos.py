import re
from pathlib import Path

from agents.ppo.train import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
BAT = ROOT / "entrenar_experimentos.bat"
FAIL = " || (pause & exit /b 1)"
HEADER = [
    "@echo off",
    'cd /d "%~dp0"',
    "set PYTHONUTF8=1",
    r"call scripts\buscar_python.bat",
    "if not defined PY (pause & exit /b 1)",
    '"%PY%" -m pytest -q' + FAIL,
]


def _lines() -> list[str]:
    raw = BAT.read_bytes()
    assert raw.isascii()
    assert raw.endswith(b"\r\n") and raw.count(b"\n") == raw.count(b"\r\n")
    return raw.decode("ascii").split("\r\n")[:-1]


def _expand(text: str, names: dict[str, str]) -> str:
    for _ in range(3):
        text = re.sub(r"%(\w+)%", lambda m: names.get(m.group(1), m.group(0)), text)
    return text.replace("\\", "/")


def _steps() -> list[tuple[str, str]]:
    names, steps = {}, []
    for line in _lines():
        if line.startswith("set ") and "=" in line:
            key, _, value = line[4:].partition("=")
            names[key] = value
        match = re.match(r'if not exist (\S+) "%PY%" (.+)$', line)
        if match:
            steps.append((_expand(match.group(1), names), _expand(match.group(2).removesuffix(FAIL), names)))
    return steps


def test_experiments_bat_follows_the_bat_rules():
    lines = _lines()
    assert lines[:6] == HEADER
    titles = [re.match(r"title (\d+)/(\d+) ", line) for line in lines if re.match(r"title \d+/\d+ ", line)]
    total = int(titles[0].group(2))
    assert [int(t.group(1)) for t in titles] == list(range(1, total + 1))
    assert all(int(t.group(2)) == total for t in titles)
    for line in lines[6:]:
        if '"%PY%"' in line:
            assert line.startswith("if not exist ") and line.endswith(FAIL), line
    done = r"%X%\experimentos_listo.txt"
    assert any(line.startswith("start ") and "/min cmd /c mantener_despierta.bat --hasta " + done in line for line in lines)
    assert lines[-3:] == [f"echo listo> {done}", "title Experimentos terminados", "pause"]
    first = next(i for i, line in enumerate(lines) if line.startswith("title "))
    assert "Recompensa por partido" in lines[first]


def test_experiments_bat_waits_for_the_last_checkpoint_of_each_training():
    steps = _steps()
    assert len(steps) >= 21
    for result, command in steps:
        for path in re.findall(r"(configs/[\w.]+|scripts/\w+\.py)", command):
            assert (ROOT / path).exists(), path
        if command.startswith("scripts/train_ppo.py"):
            cfg = TrainConfig.from_yaml(ROOT / re.search(r"--config (\S+)", command).group(1))
            assert result == f"{cfg.out_dir}/iter_{cfg.iterations:06d}.pt"
        if command.startswith("scripts/train_seeds.py"):
            cfg = TrainConfig.from_yaml(ROOT / re.search(r"--config (\S+)", command).group(1))
            out = re.search(r"--out (\S+)", command).group(1)
            last = max(int(s) for s in re.search(r"--seeds ([\d ]+)", command).group(1).split())
            assert result == out.replace("{seed}", str(last)) + f"/iter_{cfg.iterations:06d}.pt"


def test_experiments_bat_runs_exploiters_first_and_analyses_last():
    commands = [command for _, command in _steps()]
    trains = [c for c in commands if "train_ppo.py" in c or "train_seeds.py" in c]
    exploiters = [re.search(r"explotador_(\w+)\.yaml", c).group(1) for c in trains if "explotador_" in c]
    assert exploiters[:3] == ["duelo", "teoria_de_juegos", "senas"] and len(exploiters) == 6
    last_exploiter = max(i for i, c in enumerate(trains) if "explotador_" in c)
    simultaneous = [i for i, c in enumerate(trains) if "--simultaneas" in c]
    sweep = [i for i, c in enumerate(trains) if "train_seeds.py" in c and "--simultaneas" not in c]
    assert last_exploiter < simultaneous[0] < min(sweep)
    spies = sorted(float(re.search(r"--spy (\S+)", trains[i]).group(1)) for i in sweep)
    assert spies == [0.0, 0.1, 0.2, 0.35, 0.5, 0.75]
    assert commands[-2].startswith("scripts/barrido_espias.py") and commands[-1].startswith("scripts/explotabilidad.py")
    last_train = max(i for i, c in enumerate(commands) if "train_" in c)
    assert all("train_" not in c for c in commands[last_train + 1 :])


def test_experiments_bat_measures_where_each_exploiter_started_with_the_same_deals():
    steps = dict(_steps())
    for config in sorted((ROOT / "configs").glob("explotador_*.yaml")):
        cfg = TrainConfig.from_yaml(config)
        final = steps[f"{cfg.out_dir}/vs_rival.json"]
        start = steps.get(f"{cfg.out_dir}/vs_rival_inicio.json")
        if cfg.fixed_opponent == f"ppo:{cfg.init_from}":
            assert start is None, config.name
            continue
        assert start is not None, config.name
        assert start.split("--json")[0] == final.split("--json")[0].replace(f"ppo:{cfg.out_dir}/last.pt", f"ppo:{cfg.init_from}")
