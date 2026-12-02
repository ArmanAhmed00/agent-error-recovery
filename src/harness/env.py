"""One ALFWorld (TextWorld) game at a time, by game id.

Uses the same wrappers as ``AlfredTWEnv.init_env`` in alfworld 0.4.2 (name demangling,
game-file info, optional hand-coded expert) but loads exactly the game you ask for.
Needs ``pip install alfworld`` and the data from ``alfworld-download`` (``$ALFWORLD_DATA``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from src.tasks import alfworld_data_root, game_file

NOTHING_HAPPENS = "Nothing happens."

_lib_cache: dict = {}


def _share_downward_lib() -> None:
    """Load fast-downward's 32 MB libdownward.so once per process.

    TextWorld's PddlEnv calls fast_downward.load_lib() in its constructor, which copies
    the library to a temp dir and dlopens the copy; the copy is never unloaded, so its
    disk space stays in use until the process exits. One env per game therefore leaks
    32 MB of disk per game (found when 3553 expert games filled the disk). The library is
    built to be reused: PddlEnv.load() re-initialises it per game (AlfredTWEnv plays all
    games through one env). We reuse one copy and allow one open game per process.
    """
    import fast_downward

    if getattr(fast_downward, "_aer_shared", False):
        return
    original = fast_downward.load_lib

    def load_once():
        if "lib" not in _lib_cache:
            _lib_cache["lib"] = original()
        return _lib_cache["lib"]

    fast_downward.load_lib = load_once
    fast_downward._aer_shared = True


@dataclass
class StepResult:
    observation: str
    done: bool
    won: bool
    admissible_commands: List[str]
    expert_plan: Optional[List[str]] = None


class AlfWorldGame:
    """Plays one game. ``expert=True`` adds the hand-coded expert's next action.

    Only one game may be open per process at a time (the planner library is shared);
    use it as a context manager, or call close() before opening the next game.
    """

    _open = 0

    def __init__(self, game_id: str, max_steps: int, data_root: Optional[str] = None, expert: bool = False):
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredExpert,
            AlfredExpertType,
            AlfredInfos,
        )

        if AlfWorldGame._open:
            raise RuntimeError("another AlfWorldGame is still open in this process; close it first")
        _share_downward_lib()
        self.game_id = game_id
        self._closed = False
        path = game_file(alfworld_data_root(data_root), game_id)
        if not path.exists():
            raise FileNotFoundError(f"{path} (is ALFWORLD_DATA set and alfworld-download done?)")
        wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
        infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        if expert:
            wrappers.append(AlfredExpert(AlfredExpertType.HANDCODED))
            infos.extras.append("expert_plan")
        env_id = textworld.gym.register_games(
            [str(path)], infos, batch_size=1, asynchronous=False,
            max_episode_steps=max_steps, wrappers=wrappers,
        )
        self._env = textworld.gym.make(env_id)
        self._expert = expert
        AlfWorldGame._open += 1

    def _result(self, obs, dones, infos) -> StepResult:
        return StepResult(
            observation=obs[0],
            done=bool(dones[0]) if dones is not None else False,
            won=bool(infos["won"][0]),
            admissible_commands=list(infos["admissible_commands"][0]),
            expert_plan=list(infos["extra.expert_plan"][0]) if self._expert else None,
        )

    def reset(self) -> StepResult:
        obs, infos = self._env.reset()
        return self._result(obs, None, infos)

    def step(self, command: str) -> StepResult:
        obs, _scores, dones, infos = self._env.step([command])
        return self._result(obs, dones, infos)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            AlfWorldGame._open -= 1
            self._env.close()

    def __enter__(self) -> "AlfWorldGame":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def is_invalid(observation: str) -> bool:
    return observation.strip() == NOTHING_HAPPENS
