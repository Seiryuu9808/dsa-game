"""Physics system for ball movement and collisions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pygame

from billiards.config import (
    BALL_RESTITUTION,
    CUSHION_RESTITUTION,
    FRICTION_PER_STEP,
    PHYSICS_DT,
    STOP_SPEED,
)
from billiards.models import PhysicsEvent
from billiards.state import GameState


@dataclass
class PhysicsStepResult:
    """Result object returned by each physics update step."""

    events: list[PhysicsEvent] = field(default_factory=list)
    all_stopped: bool = False


class PhysicsEngine:
    """Owns ball simulation and collision detection routines."""

    MAX_SUBSTEPS = 32
    MAX_TRAVEL_PER_SUBSTEP_FACTOR = 0.5
    POCKET_CAPTURE_RADIUS_FACTOR = 0.55

    def _compute_substeps(self, state: GameState, dt: float) -> int:
        """Choose substep count so fast balls do not tunnel through collisions."""
        if dt <= 0.0:
            return 1

        max_speed_sq = 0.0
        max_radius = 0.0
        for ball in state.balls:
            if ball.pocketed:
                continue
            max_speed_sq = max(max_speed_sq, ball.velocity.length_squared())
            max_radius = max(max_radius, ball.radius)

        if max_radius <= 0.0:
            return 1
        max_travel = max(1e-3, max_radius * self.MAX_TRAVEL_PER_SUBSTEP_FACTOR)
        max_speed = math.sqrt(max_speed_sq)
        required = math.ceil((max_speed * dt) / max_travel)
        return max(1, min(self.MAX_SUBSTEPS, required))

    @staticmethod
    def _segment_circle_intersects(
        start: pygame.Vector2,
        end: pygame.Vector2,
        center: pygame.Vector2,
        radius: float,
    ) -> bool:
        """Return True if line segment [start,end] intersects a circle."""
        segment = end - start
        seg_len_sq = segment.length_squared()
        if seg_len_sq <= 1e-12:
            return (start - center).length_squared() <= radius * radius

        t = (center - start).dot(segment) / seg_len_sq
        t = max(0.0, min(1.0, t))
        closest = start + segment * t
        return (closest - center).length_squared() <= radius * radius

    def step(self, state: GameState, dt: float) -> PhysicsStepResult:
        """Advance the table by dt and return emitted physics events."""
        events: list[PhysicsEvent] = []
        if dt <= 0.0:
            return PhysicsStepResult(events=events, all_stopped=state.all_balls_stopped(STOP_SPEED))

        substeps = self._compute_substeps(state, dt)
        sub_dt = dt / substeps

        for _ in range(substeps):
            previous_positions = {
                id(ball): ball.position.copy()
                for ball in state.balls
                if not ball.pocketed
            }

            self.update_positions(state, sub_dt)
            events.extend(self.resolve_ball_ball_collisions(state))
            events.extend(self.detect_pocketed_balls(state, previous_positions))
            events.extend(self.resolve_ball_cushion_collisions(state))
            events.extend(self.detect_pocketed_balls(state, previous_positions))

        return PhysicsStepResult(events=events, all_stopped=state.all_balls_stopped(STOP_SPEED))

    def update_positions(self, state: GameState, dt: float) -> None:
        """Move active balls and apply friction."""
        if dt <= 0.0:
            return

        step_ratio = dt / PHYSICS_DT if PHYSICS_DT > 0.0 else 1.0
        damping = FRICTION_PER_STEP ** step_ratio
        stop_speed_sq = STOP_SPEED * STOP_SPEED

        for ball in state.balls:
            if ball.pocketed:
                continue
            ball.position += ball.velocity * dt
            ball.velocity *= damping
            if ball.velocity.length_squared() < stop_speed_sq:
                ball.velocity.update(0.0, 0.0)

    def resolve_ball_ball_collisions(self, state: GameState) -> list[PhysicsEvent]:
        """Resolve active ball-ball overlaps and return collision events."""
        events: list[PhysicsEvent] = []
        active_balls = [ball for ball in state.balls if not ball.pocketed]

        for i in range(len(active_balls)):
            ball_a = active_balls[i]
            for j in range(i + 1, len(active_balls)):
                ball_b = active_balls[j]

                delta = ball_b.position - ball_a.position
                dist_sq = delta.length_squared()
                min_dist = ball_a.radius + ball_b.radius

                if dist_sq >= min_dist * min_dist:
                    continue

                if dist_sq <= 1e-12:
                    normal = pygame.Vector2(1.0, 0.0)
                    dist = 0.0
                else:
                    dist = math.sqrt(dist_sq)
                    normal = delta / dist

                overlap = min_dist - dist
                correction = normal * (overlap * 0.5)
                ball_a.position -= correction
                ball_b.position += correction

                rel_velocity = ball_b.velocity - ball_a.velocity
                speed = rel_velocity.dot(normal)

                if speed >= 0.0:
                    continue

                va_n = normal * ball_a.velocity.dot(normal)
                vb_n = normal * ball_b.velocity.dot(normal)

                va_t = ball_a.velocity - va_n
                vb_t = ball_b.velocity - vb_n

                e = BALL_RESTITUTION

                va_n_new = ((1.0 - e) * va_n + (1.0 + e) * vb_n) * 0.5
                vb_n_new = ((1.0 + e) * va_n + (1.0 - e) * vb_n) * 0.5

                ball_a.velocity = va_t + va_n_new
                ball_b.velocity = vb_t + vb_n_new
                events.append(
                    PhysicsEvent(
                        event_type="ball_collision",
                        ball_number=ball_a.number,
                        other_ball_number=ball_b.number,
                    )
                )

        return events

    def resolve_ball_cushion_collisions(self, state: GameState) -> list[PhysicsEvent]:
        """Resolve active ball-cushion contacts and return collision events."""
        events: list[PhysicsEvent] = []
        if state.table is None:
            return events

        y_top = state.table.play_rect.top
        y_bot = state.table.play_rect.bottom
        x_left = state.table.play_rect.left
        x_right = state.table.play_rect.right

        for ball in state.balls:
            if ball.pocketed:
                continue

            collided = False

            if ball.position.x - ball.radius < x_left:
                ball.position.x = x_left + ball.radius
                ball.velocity.x = abs(ball.velocity.x)
                collided = True
            elif ball.position.x + ball.radius > x_right:
                ball.position.x = x_right - ball.radius
                ball.velocity.x = -abs(ball.velocity.x)
                collided = True

            if ball.position.y - ball.radius < y_top:
                ball.position.y = y_top + ball.radius
                ball.velocity.y = abs(ball.velocity.y)
                collided = True
            elif ball.position.y + ball.radius > y_bot:
                ball.position.y = y_bot - ball.radius
                ball.velocity.y = -abs(ball.velocity.y)
                collided = True

            if collided:
                ball.velocity *= CUSHION_RESTITUTION
                events.append(
                    PhysicsEvent(
                        event_type="cushion_collision",
                        ball_number=ball.number,
                    )
                )

        return events

    def detect_pocketed_balls(
        self,
        state: GameState,
        previous_positions: dict[int, pygame.Vector2] | None = None,
    ) -> list[PhysicsEvent]:
        """Mark balls captured by pockets and return pocket events."""
        events: list[PhysicsEvent] = []
        if state.table is None:
            return events

        for ball in state.balls:
            if ball.pocketed:
                continue

            if previous_positions is not None:
                start_pos = previous_positions.get(id(ball), ball.position)
            else:
                start_pos = ball.position
            end_pos = ball.position

            for pocket in state.table.pockets:
                capture_radius = pocket.radius + ball.radius * self.POCKET_CAPTURE_RADIUS_FACTOR
                if self._segment_circle_intersects(start_pos, end_pos, pocket.position, capture_radius):
                    ball.pocketed = True
                    ball.velocity.update(0.0, 0.0)
                    events.append(
                        PhysicsEvent(
                            event_type="pocketed",
                            ball_number=ball.number,
                        )
                    )
                    break

        return events
