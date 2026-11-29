import json
import subprocess
import sys
from pathlib import Path

from agents.ppo.net import NetConfig, build_net, save_checkpoint
from truco.rules import Rules

ROOT = Path(__file__).resolve().parents[1]


def _fake_run(base, name, rules, finished=True):
    run = base / name
    run.mkdir(parents=True)
    net = build_net(rules, NetConfig(hidden=8, depth=1))
    (run / "config.json").write_text(json.dumps({"rules": rules.to_dict(), "iterations": 1}), encoding="utf-8")
    save_checkpoint(run / "last.pt", net, rules, {"iteration": 1 if finished else 0})
    if finished:
        save_checkpoint(run / "iter_000001.pt", net, rules, {"iteration": 1})


def _run(base, out):
    cmd = [sys.executable, str(ROOT / "scripts" / "barrido_espias.py"), "--base", str(base), "--out", str(out), "--manos", "30", "--partidos", "2"]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=600)
    assert done.returncode == 0, done.stderr
    return json.loads((out / "barrido.json").read_text(encoding="utf-8")), done.stdout


def test_sweep_groups_runs_compares_simultaneous_and_reuses_what_was_done(tmp_path):
    base = tmp_path / "barrido"
    out = base / "resultados"
    _fake_run(base, "espias_0.2/seed_0", Rules(spy_prob=0.2))
    _fake_run(base, "simultaneas_0.2/seed_0", Rules(spy_prob=0.2, simultaneous_signals=True))
    _fake_run(base, "espias_0.5/seed_0", Rules(spy_prob=0.5), finished=False)
    summary, stdout = _run(base, out)
    assert [g["spy_prob"] for g in summary["barrido"]] == [0.2]
    assert len(summary["corridas"]) == 2
    seq, sim = summary["comparacion"]["en_orden"], summary["comparacion"]["simultaneas"]
    assert not seq["simultaneas"] and sim["simultaneas"]
    assert set(seq["por_posicion"]) == {"mano", "segundo", "tercero", "pie"}
    assert "bits_con_seña_del_compañero" in sim["por_posicion"]["pie"]
    assert sim["vs_clasico_juntando_semillas"]["partidos"] == 2
    for metric in ("bits_mejor_carta", "bits_envido", "tasa_vs_clasico"):
        assert seq[metric]["valores"] and seq[metric]["desvio"] == 0.0
    for name in ("bits_segun_espionaje.png", "en_orden_vs_simultaneas.png"):
        assert (out / name).stat().st_size > 0
    assert "espían  20%" in stdout
    cache = next((out / "corridas").glob("espias_0.2*.json"))
    cached = json.loads(cache.read_text(encoding="utf-8"))
    cached["bits_envido"] = 9.0
    cache.write_text(json.dumps(cached), encoding="utf-8")
    again, _ = _run(base, out)
    assert again["barrido"][0]["bits_envido"]["media"] == 9.0
