"""Shared game mode identifiers and helpers."""

from __future__ import annotations


LEGACY_CPU_MODE = "player_vs_cpu"
CPU_MODE_EASY = "player_vs_cpu_easy"
CPU_MODE_MEDIUM = "player_vs_cpu_medium"
CPU_MODE_HARD = "player_vs_cpu_hard"
CPU_MODE_INSANE = "player_vs_cpu_insane"
PLAYER_VS_PLAYER_MODE = "player_vs_player"
DEFAULT_GAME_MODE = CPU_MODE_MEDIUM

CPU_MODE_DIFFICULTIES = {
    LEGACY_CPU_MODE: "medium",
    CPU_MODE_EASY: "easy",
    CPU_MODE_MEDIUM: "medium",
    CPU_MODE_HARD: "hard",
    CPU_MODE_INSANE: "insane",
}

VALID_GAME_MODES = (*CPU_MODE_DIFFICULTIES.keys(), PLAYER_VS_PLAYER_MODE)


def normalize_game_mode(mode: str) -> str:
    """Return a supported internal game mode string."""
    if mode == LEGACY_CPU_MODE:
        return DEFAULT_GAME_MODE
    if mode in VALID_GAME_MODES:
        return mode
    return DEFAULT_GAME_MODE


def difficulty_for_mode(mode: str) -> str:
    """Return CPU difficulty encoded by a player-vs-bot mode."""
    return CPU_MODE_DIFFICULTIES.get(mode, "medium")


def label_for_mode(mode: str) -> str:
    """Return a compact display label for the HUD."""
    if mode == PLAYER_VS_PLAYER_MODE:
        return "Player vs Player"
    return f"Bot {difficulty_for_mode(mode).title()}"
