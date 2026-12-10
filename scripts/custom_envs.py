"""Our own environments for Claim 4 ("does H still predict difficulty outside BRIDGE?").

Two groups, chosen so that H, EPW and "how often a random player wins" (1/P) disagree:

1. Corridor tasks (MiniGrid, same wrappers, observations, 6 actions and 100-step limit as BRIDGE MiniGrid).
   Three corridor layouts (S, M, L: about 7, 16 and 27 actions on the shortest path), each with three rewards:
     Sparse  +1 for reaching the goal, nothing else.
     Coins   the same, plus +0.1 for each coin (yellow tile) on the path; a coin disappears once collected.
             The corridor is one cell wide, so every goal-reaching episode collects every coin: P(random
             episode optimal) is the same as for Sparse, but rewards now come at almost every step.
     Trap    the same as Sparse, plus a decoy (purple tile) two cells behind the start that ends the
             episode with +0.5. A random player finds the decoy far more often than the goal.
   The layouts are identical across the three reward types, so only the rewards differ.
   Coins and decoys are MiniGrid Floor tiles (yellow / purple), because the authors' state save/restore
   (effective_horizon.envs.minigrid.StateWrapper) rebuilds every object from its standard type and colour.

2. The paper's Figure 2 toy tasks (analysis/figure2_synthetic.py): a path of T steps with A = 4 actions,
   one correct action per step. Sparse (+1 only for completing the path), Dense (+1 per correct action),
   Delayed (the count of correct actions paid at the last step). Played straight from their exact tables;
   the observation is a one-hot code of the table state. Registered as EHR/fig2_<kind>_T<T>_A4-v0, and with the action
   labels shuffled in every state as EHR/fig2shuf_<kind>_T<T>_A4-v0 (in fig2_* the correct action is always action 0,
   which a neural network can learn once for all states; see analysis/build_toy_shuffled.py).

Importing this module registers everything with gymnasium. The corridor tasks are used as
`BRIDGE/MiniGrid-EHRCorridor<layout>-<reward>-v0`: the authors' full MiniGrid wrapper stack
(effective_horizon.envs.minigrid.wrap_minigrid_env) plus CorridorRewards outside it.
"""
import os

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register, registry
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Floor, Goal, Wall
from minigrid.minigrid_env import MiniGridEnv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOY_DIR = os.path.join(REPO_ROOT, "data", "custom_mdps")

COIN_COLOR, DECOY_COLOR = "yellow", "purple"
COIN_REWARD, DECOY_REWARD = 0.1, 0.5

# '#' wall, '.' corridor, 'S' start (facing east), 'G' goal, 'D' dead end two cells behind the start
# (the decoy in Trap, plain corridor otherwise).
LAYOUTS = {
    "S": ["########",
          "#D.S...#",
          "######.#",
          "######.#",
          "######G#",
          "########"],
    "M": ["##########",
          "#D.S.....#",
          "########.#",
          "#G.......#",
          "##########"],
    "L": ["##########",
          "#D.S.....#",
          "########.#",
          "#........#",
          "#.########",
          "#.......G#",
          "##########"],
}


def trap_distance_layout(k):
    """Corridor M with the dead end (decoy) k cells behind the start instead of 2; same goal path as M.
    Added 19 Nov 2026 for the optional Claim 4 test "how far must the decoy be before H's 'impossible' holds?"."""
    w = k + 8
    return ["#" * w,
            "#D" + "." * (k - 1) + "S" + "." * 5 + "#",
            "#" * (k + 6) + ".#",
            "#" * (k - 1) + "G" + "." * 7 + "#",
            "#" * w]


assert trap_distance_layout(2) == LAYOUTS["M"]
for _k in (5, 8):
    LAYOUTS[f"Md{_k}"] = trap_distance_layout(_k)

REWARD_TYPES = ["Sparse", "Coins", "Trap"]
# reward types built per layout: the trap-distance layouts only need Sparse (baseline) and Trap
LAYOUT_REWARDS = {**{l: REWARD_TYPES for l in "SML"}, "Md5": ["Sparse", "Trap"], "Md8": ["Sparse", "Trap"]}
TOY_KINDS, TOY_T, TOY_A = ["sparse", "dense", "delayed"], [5, 10, 20], 4
# "fig2": the toys as built by analysis/figure2_synthetic.py (correct action = action 0 at every step);
# "fig2shuf": the same toys with the action labels shuffled in every state (analysis/build_toy_shuffled.py).
TOY_VARIANTS = ["fig2", "fig2shuf"]


def main_path(rows):
    """Corridor cells from the start to the goal (excluding both), in order, by walking the 1-wide corridor."""
    cells = {(x, y) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch != "#"}
    start = next((x, y) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch == "S")
    goal = next((x, y) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch == "G")
    prev, cur, path = None, start, []
    while cur != goal:
        nxt = [(cur[0] + dx, cur[1] + dy) for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]]
        nxt = [c for c in nxt if c in cells and c != prev and rows[c[1]][c[0]] not in "D"
               and not (cur == start and c[0] < start[0])]
        assert len(nxt) == 1, f"corridor must not branch after the start: {cur} -> {nxt}"
        prev, cur = cur, nxt[0]
        if cur != goal:
            path.append(cur)
    return path


class CorridorEnv(MiniGridEnv):
    def __init__(self, layout="M", reward_type="Sparse", **kwargs):
        self.rows, self.reward_type = LAYOUTS[layout], reward_type
        super().__init__(mission_space=MissionSpace(mission_func=lambda: "reach the green goal"),
                         width=len(self.rows[0]), height=len(self.rows), max_steps=10_000,
                         see_through_walls=True, **kwargs)

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        for y, r in enumerate(self.rows):
            for x, ch in enumerate(r):
                if ch == "#":
                    self.grid.set(x, y, Wall())
                elif ch == "G":
                    self.grid.set(x, y, Goal())
                elif ch == "D" and self.reward_type == "Trap":
                    self.grid.set(x, y, Floor(DECOY_COLOR))
                elif ch == "S":
                    self.agent_pos, self.agent_dir = (x, y), 0
        if self.reward_type == "Coins":
            for x, y in main_path(self.rows):
                self.grid.set(x, y, Floor(COIN_COLOR))

    def _reward(self):
        return 1.0

    def step(self, action):
        # The base reward stays binary (1 at the goal, else 0), as the authors' DeterministicWrapper turns any
        # positive reward into 1. Coins and the decoy are reported in `info` and paid by CorridorRewards, which
        # sits outside the authors' wrappers (like their own shaping bonuses).
        obs, reward, terminated, truncated, info = super().step(action)
        info["ehr_event"] = None
        cell = self.grid.get(*self.agent_pos)
        if isinstance(cell, Floor) and action == self.actions.forward:
            if cell.color == COIN_COLOR:
                info["ehr_event"] = "coin"
                self.grid.set(*self.agent_pos, None)
            elif cell.color == DECOY_COLOR:
                info["ehr_event"] = "decoy"
                terminated = True
        return obs, reward, terminated, truncated, info


class CorridorRewards(gym.Wrapper):
    """Pays +COIN_REWARD per coin and DECOY_REWARD (instead of nothing) for the decoy."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        ev = info.get("ehr_event")
        if ev == "coin":
            reward = float(reward) + COIN_REWARD
        elif ev == "decoy":
            reward = DECOY_REWARD
        return obs, reward, terminated, truncated, info


def raw_corridor_id(layout, reward_type):
    # Deliberately not starting with "MiniGrid": effective_horizon would otherwise register its own BRIDGE/ copy
    # (without CorridorRewards) under the same name.
    return f"EHRRaw-Corridor{layout}-{reward_type}-v0"


def corridor_id(layout, reward_type):
    return f"MiniGrid-EHRCorridor{layout}-{reward_type}-v0"


def corridor_maker(layout, reward_type):
    def make(**kwargs):
        from effective_horizon.envs.minigrid import build_env_maker
        env = build_env_maker(raw_corridor_id(layout, reward_type))()
        out = CorridorRewards(env)
        out.horizon = 100
        return out
    return make


class TabularMDPEnv(gym.Env):
    """Plays an exact tabular MDP (transitions (S, A) with -1 = episode ends, rewards (S, A)) from state 0.
    Observation: one-hot code of the current state."""

    def __init__(self, npz_path, horizon):
        z = np.load(npz_path)
        self.tr, self.R = z["transitions"].astype(np.int64), z["rewards"].astype(np.float64)
        self.S, A = self.tr.shape
        self.horizon = horizon
        self.observation_space = gym.spaces.Box(0.0, 1.0, (self.S,), np.float32)
        self.action_space = gym.spaces.Discrete(A)
        self.s, self.t = 0, 0

    def _obs(self):
        o = np.zeros(self.S, np.float32)
        o[self.s] = 1.0
        return o

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.s, self.t = 0, 0
        return self._obs(), {}

    def step(self, action):
        r = float(self.R[self.s, action])
        nxt = int(self.tr[self.s, action])
        self.t += 1
        terminated = nxt < 0
        if not terminated:
            self.s = nxt
        return self._obs(), r, terminated, self.t >= self.horizon and not terminated, {}


def toy_name(kind, T, variant="fig2"):
    return f"{variant}_{kind}_T{T}_A{TOY_A}"


def _register_all():
    for layout in LAYOUTS:
        for rt in LAYOUT_REWARDS[layout]:
            if raw_corridor_id(layout, rt) not in registry:
                register(id=raw_corridor_id(layout, rt), entry_point=CorridorEnv,
                         kwargs={"layout": layout, "reward_type": rt})
            b = f"BRIDGE/{corridor_id(layout, rt)}"
            if b not in registry:
                register(id=b, entry_point=corridor_maker(layout, rt), max_episode_steps=100)
    for variant in TOY_VARIANTS:
        for kind in TOY_KINDS:
            for T in TOY_T:
                i = f"EHR/{toy_name(kind, T, variant)}-v0"
                p = os.path.join(TOY_DIR, toy_name(kind, T, variant), "consolidated.npz")
                if i not in registry:
                    register(id=i, entry_point=TabularMDPEnv, kwargs={"npz_path": p, "horizon": T},
                             max_episode_steps=T)


_register_all()
