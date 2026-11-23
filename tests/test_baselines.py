import numpy as np
import pytest

from arena.baselines import BASELINES
from arena.baselines.drive import drive
from arena.loop import evaluate, run_episode, train
from arena.metrics import curve_auc, forgetting, summarize
from arena.runner import compatible, run_one
from arena.worlds import WORLDS, make_world

PAIRS = [(a, w) for a in sorted(BASELINES) for w in sorted(WORLDS) if compatible(a, w)]


@pytest.mark.parametrize("agent,world", PAIRS)
def test_every_compatible_pair_runs(agent, world):
    tw = make_world(world, seed=0, split="train")
    ew = make_world(world, seed=0, split="eval")
    sock = BASELINES[agent]().plug(tw.nerves, tw.motor, seed=0)
    for _ in range(2):
        run_episode(tw, sock, learn=True)
    score = evaluate(tw, ew, sock, episodes=1)
    assert np.isfinite(score)


def test_compatibility_rules():
    assert compatible("transformer", "text")
    assert not compatible("transformer", "pong")
    assert not compatible("dqn", "text")
    assert compatible("dqn+drive", "survival")
    assert not compatible("dqn+drive", "pong")
    assert compatible("lookup", "text") and compatible("lookup", "pong")


def test_compatibility_rules_for_continuous_bodies():
    assert compatible("sac", "pendulum") and compatible("random", "pendulum")
    assert not compatible("dqn", "pendulum") and not compatible("ppo", "pendulum")
    assert not compatible("knn_episodic", "pendulum") and not compatible("sac", "pong")


def test_random_play_on_a_continuous_body_gives_a_movement_within_reach():
    world = make_world("pendulum", 0, "train")
    action = BASELINES["random"]().plug(world.nerves, world.motor, 0).act(world.reset(), 0.0, True)
    assert action.shape == (1,) and -1.0 <= action[0] <= 1.0


@pytest.mark.slow
def test_sac_swings_the_pendulum_up():
    tw, ew = make_world("pendulum", 0, "train"), make_world("pendulum", 0, "eval")
    sock = BASELINES["sac"]().plug(tw.nerves, tw.motor, seed=0)
    assert train(tw, ew, sock, 20_000, 4, 5, 10).final > -400


def test_drive_falls_as_the_body_recovers():
    assert drive(np.array([1.0, 1.0, 1.0])) == 0.0
    assert drive(np.array([0.2, 0.9, 1.0])) > drive(np.array([0.6, 0.9, 1.0]))


def test_ngram_lookup_beats_uniform_on_text():
    tw = make_world("text", seed=0, split="train")
    ew = make_world("text", seed=0, split="eval")
    sock = BASELINES["lookup"]().plug(tw.nerves, tw.motor, seed=0)
    res = train(tw, ew, sock, budget=20_000, checkpoints=1, eval_episodes=1, final_episodes=2)
    assert res.final < np.log2(tw.nerves.size) - 1.0


def test_dqn_clearly_beats_random_on_the_bandit():
    out = run_one("dqn", "bandit", seed=0, quick=False)
    # Random play earns 0.35 and perfect play 0.8. Rules keep switching, so a
    # learner that adapts slowly lands in between; that gap is the point.
    assert out["final"] > 0.45


def test_metrics():
    s = summarize([1.0, 2.0, 3.0])
    assert s.mean == 2.0 and s.ci95 > 0 and s.n == 3
    assert curve_auc([(1, 0.0), (2, 1.0)]) == 0.5
    assert forgetting(0.9, 0.6) == pytest.approx(0.3)
    assert forgetting(2.0, 2.5, higher_is_better=False) == pytest.approx(0.5)


@pytest.mark.slow
@pytest.mark.parametrize("agent", ["dqn", "ppo"])
def test_backprop_rivals_solve_cartpole(agent):
    # One seed can end on a dip (PPO seed 0 ends at 430); the Phase 0 gate
    # judges the 10-seed mean. This only checks that the recipe can solve it.
    out = run_one(agent, "cartpole", seed=0, quick=False)
    assert max(score for _, score in out["curve"]) >= 475


def test_transformer_cached_decoding_matches_full_forward():
    import torch

    from arena.baselines.sequence import SeqConfig, _Transformer

    torch.manual_seed(0)
    net = _Transformer(vocab=11, cfg=SeqConfig(dim=32, layers=2, heads=4, context=16)).eval()  # decoding runs in eval mode
    seq = torch.randint(0, 11, (1, 12))
    with torch.no_grad():
        full, _ = net(seq)
        out, cache = net(seq[:, :1])
        steps = [out[0, -1]]
        for i in range(1, 12):
            out, cache = net(seq[:, i:i + 1], cache)
            steps.append(out[0, -1])
    torch.testing.assert_close(torch.stack(steps), full[0], rtol=1e-4, atol=1e-5)


def test_ngram_interpolates_shorter_contexts():
    from arena.baselines.memory import LookupSocket
    from arena.protocol import MotorSpec, NerveSpec

    sock = LookupSocket(NerveSpec(size=3, kind="categorical"), MotorSpec(size=1), seed=0)
    onehot = np.eye(3, dtype=np.float32)
    for s in [0, 1, 2] * 50:
        sock.act(onehot[s], 0.0, learn=True)
    sock.end(None, 0.0, False, learn=True)
    sock.act(onehot[2], 0.0, learn=False)  # unseen 1-symbol start of a new episode
    probs = sock.predict()
    assert probs.argmax() == 0 and probs.sum() == pytest.approx(1.0)


def test_malformed_predictions_are_rejected():
    from arena.loop import checked_probs

    with pytest.raises(ValueError):
        checked_probs(np.ones(4), size=5)
    with pytest.raises(ValueError):
        checked_probs(np.array([1.0, -0.5, 0.5]), size=3)
    np.testing.assert_allclose(checked_probs(np.ones(4), size=4), np.full(4, 0.25))


def test_transformer_cached_block_of_tokens_matches_full_forward():
    import torch

    from arena.baselines.sequence import SeqConfig, _Transformer

    torch.manual_seed(1)
    net = _Transformer(vocab=7, cfg=SeqConfig(dim=32, layers=2, heads=4, context=16)).eval()  # decoding runs in eval mode
    seq = torch.randint(0, 7, (1, 10))
    with torch.no_grad():
        full, _ = net(seq)
        _, cache = net(seq[:, :4])
        tail, _ = net(seq[:, 4:], cache)  # several new tokens at once
    torch.testing.assert_close(tail[0], full[0, 4:], rtol=1e-4, atol=1e-5)
