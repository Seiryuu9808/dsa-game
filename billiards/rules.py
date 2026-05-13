"""Rules engine for simplified 8-ball turn logic."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from billiards.models import PhysicsEvent
from billiards.state import GameState


@dataclass
class ShotEvaluation:
    """Result of applying rules after one completed shot."""

    foul: bool
    keep_turn: bool
    winner_index: int | None
    message: str


class RulesEngine:
    """Evaluate shot outcomes for one completed turn."""

    def _group_from_number(self, number: int) -> str | None:
        """Map ball number to table group."""
        if 1 <= number <= 7:
            return "solid"
        if 9 <= number <= 15:
            return "stripe"
        if number == 8:
            return "eight"
        return None

    @staticmethod
    def _pocketed_numbers(events: list[PhysicsEvent]) -> list[int]:
        """Extract all pocketed ball numbers from one shot."""
        return [evt.ball_number for evt in events if evt.event_type == "pocketed"]

    def _remaining_group_numbers(self, state: GameState, group: str | None) -> list[int]:
        """Return un-pocketed numbers still remaining for a group."""
        if group == "solid":
            target_numbers = range(1, 8)
        elif group == "stripe":
            target_numbers = range(9, 16)
        else:
            return []

        return [
            ball.number
            for ball in state.balls
            if not ball.pocketed and ball.number in target_numbers
        ]

    def eight_ball_is_legal(self, state: GameState) -> bool:
        """Return whether the current player may legally target the 8 ball."""
        player_group = state.current_player().group
        if player_group not in ("solid", "stripe"):
            return False
        return not self._remaining_group_numbers(state, player_group)

    def _sync_group_scores(self, state: GameState) -> None:
        """Set scores from all pocketed balls after groups are known."""
        if not state.players or state.players[0].group is None or state.players[1].group is None:
            return

        for player in state.players:
            player.score = sum(
                1
                for ball in state.balls
                if ball.pocketed and self._group_from_number(ball.number) == player.group
            )

    def _pocketed_object_ball_on_break(self, pocketed_numbers: list[int]) -> bool:
        """Return True when a solid or stripe was made on the break."""
        for ball_number in pocketed_numbers:
            if self._group_from_number(ball_number) in ("solid", "stripe"):
                return True
        return False

    def _respotted_cue_position(self, state: GameState) -> pygame.Vector2 | None:
        """Find a clear cue-ball respot after a scratch."""
        if state.table is None:
            return None

        cue_ball = next((ball for ball in state.balls if ball.number == 0), None)
        if cue_ball is None:
            return None

        rect = state.table.play_rect
        base = pygame.Vector2(rect.left + rect.width * 0.23, rect.centery)
        offsets = [pygame.Vector2(0.0, 0.0)]
        spacing = cue_ball.radius * 2.4

        for ring in range(1, 7):
            offsets.extend(
                [
                    pygame.Vector2(spacing * ring, 0.0),
                    pygame.Vector2(-spacing * ring, 0.0),
                    pygame.Vector2(0.0, spacing * ring),
                    pygame.Vector2(0.0, -spacing * ring),
                    pygame.Vector2(spacing * ring, spacing * ring),
                    pygame.Vector2(spacing * ring, -spacing * ring),
                    pygame.Vector2(-spacing * ring, spacing * ring),
                    pygame.Vector2(-spacing * ring, -spacing * ring),
                ]
            )

        object_balls = [ball for ball in state.balls if ball.number != 0 and not ball.pocketed]
        for offset in offsets:
            candidate = base + offset
            if not (
                rect.left + cue_ball.radius <= candidate.x <= rect.right - cue_ball.radius
                and rect.top + cue_ball.radius <= candidate.y <= rect.bottom - cue_ball.radius
            ):
                continue
            clear_of_object_balls = all(
                (ball.position - candidate).length_squared() > (ball.radius + cue_ball.radius) ** 2
                for ball in object_balls
            )
            if clear_of_object_balls:
                return candidate

        return base

    def _respotted_cue_ball_after_scratch(self, state: GameState, pocketed_numbers: list[int]) -> None:
        """Put the cue ball back on the table after a cue-ball scratch."""
        if 0 not in pocketed_numbers:
            return

        cue_ball = next((ball for ball in state.balls if ball.number == 0), None)
        respot = self._respotted_cue_position(state)
        if cue_ball is None or respot is None:
            return

        cue_ball.position = respot
        cue_ball.velocity.update(0.0, 0.0)
        cue_ball.pocketed = False

    def _resolve_eight_ball(
        self,
        state: GameState,
        pocketed_numbers: list[int],
        foul: bool,
    ) -> tuple[int | None, str]:
        """Return winner and message when the 8 ball is pocketed."""
        if 8 not in pocketed_numbers:
            return None, ""

        if foul:
            return 1 - state.current_player_index, "Lose the game"

        if state.turn.eight_ball_was_legal:
            return state.current_player_index, "Win the game"
        return 1 - state.current_player_index, "Lose the game"

    def _legal_contact_and_post_condition(
        self,
        state: GameState,
        events: list[PhysicsEvent],
        pocketed_numbers: list[int],
    ) -> bool:
        """Check first contact plus post-contact condition."""
        first_contact_ok = self.validate_first_contact(state, events)
        post_contact_ok = self.cushion_hit(state, events) or bool(pocketed_numbers)
        return first_contact_ok and post_contact_ok

    def evaluate_and_update_shot_end(self, state: GameState, events: list[PhysicsEvent]) -> ShotEvaluation:
        """Evaluate shot events and mutate game state with outcomes."""
        pocketed_numbers = self._pocketed_numbers(events)
        foul = not self._legal_contact_and_post_condition(state, events, pocketed_numbers)
        keep_turn = False
        winner_index: int | None = None
        message = ""

        was_break_shot = state.is_break_shot

        if not was_break_shot:
            self.assign_groups(state, pocketed_numbers)

        self._sync_group_scores(state)

        if 0 in pocketed_numbers:
            foul = True
            keep_turn = False

        if 8 in pocketed_numbers:
            keep_turn = False
            winner_index, message = self._resolve_eight_ball(state, pocketed_numbers, foul)
        if winner_index is None and not foul:
            if was_break_shot and self._pocketed_object_ball_on_break(pocketed_numbers):
                keep_turn = True
            else:
                for ball in pocketed_numbers:
                    if self._group_from_number(ball) == state.current_player().group:
                        keep_turn = True
                        break

        if was_break_shot:
            state.is_break_shot = False

        self._respotted_cue_ball_after_scratch(state, pocketed_numbers)

        return ShotEvaluation(
            foul=foul,
            keep_turn=keep_turn,
            winner_index=winner_index,
            message=message,
        )

    def cushion_hit(self, state: GameState, events: list[PhysicsEvent]) -> bool:
        """Return whether shot satisfies cushion-contact requirement."""
        if state.is_break_shot:
            cushion_contacts = 0
            for evt in events:
                if evt.event_type == "cushion_collision" and evt.ball_number != 0:
                    cushion_contacts += 1
                    if cushion_contacts >= 4:
                        return True
            return False

        for evt in events:
            if evt.event_type == "cushion_collision":
                return True
        return False

    def assign_groups(self, state: GameState, pocketed_numbers: list[int]) -> None:
        """Assign groups on first solid/stripe pocket when table is open."""
        player = state.current_player()
        opponent = state.opponent_player()
        if player.group is not None and opponent.group is not None:
            return

        for ball_number in pocketed_numbers:
            group = self._group_from_number(ball_number)
            if group not in ("solid", "stripe"):
                continue
            player.group = group
            opponent.group = "stripe" if group == "solid" else "solid"
            return

    def validate_first_contact(self, state: GameState, events: list[PhysicsEvent]) -> bool:
        """Validate cue ball first contacts a legal target."""
        if state.is_break_shot:
            return True

        first_hit: int | None = None
        for evt in events:
            if evt.event_type != "ball_collision":
                continue

            a = evt.ball_number
            b = evt.other_ball_number
            if b is None:
                continue

            if a == 0 and b != 0:
                first_hit = b
                break
            if a != 0 and b == 0:
                first_hit = a
                break

        if first_hit is None:
            return False

        player_group = state.current_player().group
        if player_group is None:
            return first_hit != 8
        if state.turn.eight_ball_was_legal:
            return first_hit == 8
        return self._group_from_number(first_hit) == player_group


