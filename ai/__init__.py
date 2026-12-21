"""AI package for Quoridor: shared interface, Easy, Medium, and Hard agents."""

from .base import Agent
from .easy import GreedyAgent, RandomAgent
from .eval import DEFAULT_WEIGHTS, evaluate
from .search import AlphaBetaIDAgent, MinimaxAgent, get_ordered_moves

__all__ = [
    "Agent",
    "RandomAgent",
    "GreedyAgent",
    "DEFAULT_WEIGHTS",
    "evaluate",
    "MinimaxAgent",
    "AlphaBetaIDAgent",
    "get_ordered_moves",
]