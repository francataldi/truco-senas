import torch

from agents.ppo.net import NetConfig, build_net, load_checkpoint, read_checkpoint_rules, save_checkpoint
from agents.ppo.numpy_net import export_checkpoint, load_numpy_policy
from agents.ppo.train import TrainConfig, train
from truco.rules import Rules


def test_fresh_checkpoint_loads_with_weights_only(tmp_path):
    rules = Rules(num_players=2, signals=False)
    net = build_net(rules, NetConfig(hidden=16, depth=1))
    path = tmp_path / "last.pt"
    save_checkpoint(path, net, rules, {"iteration": 7})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["extra"] == {"iteration": 7}
    assert read_checkpoint_rules(path) == rules
    loaded, loaded_rules, extra = load_checkpoint(path)
    assert loaded_rules == rules and extra == {"iteration": 7}
    for name, value in net.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)
    policy, policy_rules, _ = load_numpy_policy(export_checkpoint(path, tmp_path / "policy.npz"))
    assert policy_rules == rules


def test_training_state_loads_with_weights_only_and_resumes(tmp_path, capsys):
    cfg = TrainConfig(
        net={"hidden": 16, "depth": 1},
        iterations=2,
        workers=1,
        hands_per_worker=8,
        parallel_hands=4,
        minibatch=32,
        epochs=1,
        snapshot_every=1,
        save_every=1,
        eval_every=100,
        eval_matches=2,
        out_dir=str(tmp_path / "run"),
        device="cpu",
        amp=False,
    )
    train(cfg)
    state_path = tmp_path / "run" / "state.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    assert state["iteration"] == 2 and len(state["snapshots"]) == 2
    cfg.iterations = 3
    train(cfg)
    assert "retomando desde la iteracion 2" in capsys.readouterr().out
    assert torch.load(state_path, map_location="cpu", weights_only=True)["iteration"] == 3
