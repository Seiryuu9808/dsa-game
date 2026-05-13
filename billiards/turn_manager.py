"""Turn orchestration for shot lifecycle."""

from __future__ import annotations

from billiards.config import STOP_SPEED
from billiards.models import ShotPlan
from billiards.physics import PhysicsEngine
from billiards.rules import RulesEngine, ShotEvaluation
from billiards.state import GameState


class TurnManager:
    """Coordinates one full turn lifecycle."""

    def __init__(self, physics_engine: PhysicsEngine, rules_engine: RulesEngine) -> None:
        """Store system dependencies used by turn flow."""
        self.physics_engine = physics_engine
        self.rules_engine = rules_engine

    def _can_start_shot(self, state: GameState, shot: ShotPlan) -> bool:
        """Return whether a new shot may start from current table state."""
        if state.turn.shot_in_progress:
            return False
        if not state.all_balls_stopped(STOP_SPEED):
            return False
        if shot.direction.length_squared() <= 1e-8:
            return False
        return state.cue_ball() is not None

    @staticmethod
    def _clamp_force(state: GameState, force: float) -> float:
        """Clamp requested force to active cue bounds."""
        return max(state.cue.min_force, min(state.cue.max_force, force))

    def start_shot(self, state: GameState, shot: ShotPlan) -> None:
        """Mark a shot as started and apply cue-ball initial velocity."""
        if not self._can_start_shot(state, shot):
            return

        cue_ball = state.cue_ball()

        if cue_ball is None:
            return

        direction = shot.direction.normalize()
        force = self._clamp_force(state, shot.force)

        state.turn.begin_shot()
        state.turn.eight_ball_was_legal = self.rules_engine.eight_ball_is_legal(state)
        state.ball_in_hand = False
        state.cue.aim_direction = direction
        state.cue.force = force
        cue_ball.velocity = direction * force

    def update_active_shot(self, state: GameState, dt: float) -> ShotEvaluation | None:
        """Advance an active shot and return evaluation when it ends."""
        if not state.turn.shot_in_progress or dt <= 0.0:
            return None

        result = self.physics_engine.step(state, dt)
        events = result.events if isinstance(result.events, list) else []
        state.turn.record_events(events)

        if result.all_stopped:
            return self.finalize_shot(state)

        return None

    def finalize_shot(self, state: GameState) -> ShotEvaluation | None:
        """Apply rules after a shot ends and return evaluation."""
        if not state.turn.shot_in_progress:
            return None

        evaluation = self.rules_engine.evaluate_and_update_shot_end(state, state.turn.events)
        state.turn.end_shot(evaluation.foul)

        if evaluation.winner_index is not None:
            state.winner_index = evaluation.winner_index
        elif not evaluation.keep_turn:
            state.switch_turn()

        state.ball_in_hand = evaluation.foul and state.winner_index is None
        return evaluation

