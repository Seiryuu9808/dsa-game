"""Runtime launcher for menu and billiards gameplay mode."""

from __future__ import annotations

from billiards.gameplay import run_gameplay
from billiards.menu import choose_game_mode

def run_game() -> None:
    """Launch menu, then start the selected match type."""
    while True:
        mode = choose_game_mode()
        if mode is None:
            return
        action = run_gameplay(mode)
        if action != "menu":
            return


if __name__ == "__main__":
    run_game()
