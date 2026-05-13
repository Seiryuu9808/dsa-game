"""Runtime game state containers and helper methods."""

from __future__ import annotations

from dataclasses import dataclass, field

from billiards.models import Ball, Cue, PhysicsEvent, Player, Table


@dataclass
class TurnState:
    """Tracks data collected during one shot/turn."""

    shot_in_progress: bool = False
    pocketed_numbers: list[int] = field(default_factory=list)
    events: list[PhysicsEvent] = field(default_factory=list)
    foul: bool = False
    eight_ball_was_legal: bool = False

    def begin_shot(self) -> None:
        """Reset turn metrics and mark shot as active."""
        self.shot_in_progress = True
        self.pocketed_numbers.clear()
        self.events.clear()
        self.foul = False
        self.eight_ball_was_legal = False

    def record_events(self, events: list[PhysicsEvent]) -> None:
        """Append step events and update cached pocketed numbers."""
        for event in events:
            self.events.append(event)
            if event.event_type == "pocketed":
                self.pocketed_numbers.append(event.ball_number)

    def end_shot(self, foul: bool) -> None:
        """Close current shot and persist foul status."""
        self.shot_in_progress = False
        self.foul = foul


@dataclass
class GameState:
    """Top-level mutable state shared across game systems.

    This object should be passed between input, physics, rules, and renderer layers.
    """

    mode: str | None = None
    table: Table | None = None
    balls: list[Ball] = field(default_factory=list)
    players: list[Player] = field(default_factory=list)
    current_player_index: int = 0
    cue: Cue = field(default_factory=Cue)
    turn: TurnState = field(default_factory=TurnState)
    winner_index: int | None = None
    is_break_shot: bool = True
    ball_in_hand: bool = False

    def current_player(self) -> Player:
        """Return the currently active player object."""
        return self.players[self.current_player_index]

    def opponent_player(self) -> Player:
        """Return the non-active player object."""
        return self.players[1 - self.current_player_index]

    def switch_turn(self) -> None:
        """Switch active player index between 0 and 1."""
        self.current_player_index = 1 - self.current_player_index

    def ball_by_number(self, number: int | None, include_pocketed: bool = True) -> Ball | None:
        """Return a ball by number, optionally ignoring pocketed balls."""
        if number is None:
            return None
        for ball in self.balls:
            if ball.number == number and (include_pocketed or not ball.pocketed):
                return ball
        return None

    def cue_ball(self) -> Ball | None:
        """Return cue ball if present and not pocketed."""
        return self.ball_by_number(0, include_pocketed=False)

    def active_balls(self) -> list[Ball]:
        """Return all non-pocketed balls currently on table."""
        return [ball for ball in self.balls if not ball.pocketed]

    def all_balls_stopped(self, speed_threshold: float) -> bool:
        """Return True when all visible balls are below speed threshold.

        Args:
            speed_threshold: Velocity magnitude threshold considered stopped.

        Returns:
            True if no active ball exceeds the threshold.
        """
        threshold_sq = speed_threshold * speed_threshold
        for ball in self.balls:
            if ball.pocketed:
                continue
            if ball.velocity.length_squared() > threshold_sq:
                return False
        return True
