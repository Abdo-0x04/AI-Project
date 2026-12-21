"""Shared interface for all Quoridor AI agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

from core import GameState, Move


class Agent(ABC):
    """Base class returning (chosen_move, stats_dict) for every turn."""

    name: str = "Agent"

    @abstractmethod
    def choose_move(self, state: GameState) -> Tuple[Move, Dict[str, Any]]:
        """Choose a legal move for `state.current_player`.

        Stats dictionary typically includes:
          - nodes: int (positions evaluated)
          - depth: int (search depth reached)
          - elapsed_ms: float (wall-clock time in milliseconds)
        """
        raise NotImplementedError