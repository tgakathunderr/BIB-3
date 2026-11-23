"""New domains for Stage 4: MinAtar games, chess and a market stream, plugged in unchanged."""
import chess
import numpy as np
import pytest

from arena.worlds import make_world
from arena.worlds.chess_world import ChessWorld
from arena.worlds.market import MarketWorld
from arena.worlds.minatar_worlds import GAMES

E2, E4, A3 = chess.E2, chess.E4, chess.A3


@pytest.mark.parametrize("name", sorted(GAMES))
def test_a_minatar_game_shows_its_whole_screen_and_only_its_own_actions(name):
    world = make_world(name, 0, "train", scrambled=False)
    screen = world.reset()
    assert screen.shape == (100 * GAMES[name].channels,)
    assert set(np.unique(screen)) <= {0.0, 1.0}
    assert world.motor.size == len(world.env.minimal_action_set())


def test_minatar_train_and_eval_play_different_games():
    def frames(split):
        world = make_world("breakout", 0, split, scrambled=False)
        seen = [world.reset()]
        for _ in range(30):
            seen.append(world.step(0)[0])
        return np.array(seen)
    assert not np.array_equal(frames("train"), frames("eval"))


def _chess() -> ChessWorld:
    world = ChessWorld(0, "train")
    world.reset()
    return world


def test_choosing_a_square_without_a_piece_to_move_costs_a_little_and_moves_nothing():
    world = _chess()
    before = world.board.fen()
    _, reward, terminal, _ = world.step(A3)
    assert reward < 0 and not terminal
    assert world.board.fen() == before


def test_a_move_takes_two_choices_and_the_opponent_answers():
    world = _chess()
    world.step(E2)
    world.step(E4)
    assert world.board.piece_at(E4) == chess.Piece(chess.PAWN, chess.WHITE)
    assert world.board.turn == chess.WHITE and len(world.board.move_stack) == 2


def test_taking_a_piece_pays():
    world = _chess()
    world.board = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    world.step(E4)
    _, reward, _, _ = world.step(chess.D5)
    assert reward > 0


def test_after_a_few_wrong_choices_a_legal_move_is_made_for_you():
    world = _chess()
    for _ in range(ChessWorld.TRIES):
        world.step(A3)
    assert len(world.board.move_stack) == 0  # a source square was picked, not yet a move
    for _ in range(ChessWorld.TRIES):
        world.step(chess.E5)  # no first move reaches e5
    assert len(world.board.move_stack) == 2


def test_market_pays_the_position_times_the_move_less_costs():
    world = MarketWorld(0, "train")
    world.reset()
    _, reward, _, _ = world.step(2)  # long
    assert reward == pytest.approx(world.last_return - world.COST)


def test_the_market_can_be_read_by_someone_who_knows_its_leader():
    world = MarketWorld(0, "eval")
    totals = []
    for _ in range(20):
        obs, total, done = world.reset(), 0.0, False
        while not done:
            obs, reward, terminal, truncated = world.step(2 if world.leader_signal() > 0 else 0)
            total += reward
            done = terminal or truncated
        totals.append(total)
    assert np.mean(totals) > 0


def test_pendulum_is_steered_by_one_torque_and_never_pays_for_it():
    world = make_world("pendulum", 0, "train", scrambled=False)
    assert world.motor.kind == "continuous" and world.motor.size == 1
    assert world.reset().shape == (3,)
    _, reward, terminal, _ = world.step(np.array([0.3]))
    assert reward <= 0.0 and not terminal


def test_pendulum_holds_a_torque_beyond_reach_to_the_limit():
    def after(torque):
        world = make_world("pendulum", 0, "train", scrambled=False)
        world.reset()
        return world.step(np.array([torque]))[0]
    assert np.allclose(after(1.0), after(7.0))
    assert not np.allclose(after(1.0), after(-1.0))


def test_pendulum_episodes_end_only_by_running_out_of_time():
    world = make_world("pendulum", 0, "train")
    world.reset()
    ends = [world.step(np.zeros(1))[2:] for _ in range(200)]
    assert ends[-1] == (False, True) and not any(any(e) for e in ends[:-1])
