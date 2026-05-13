"""Lightweight table feedback effects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import pygame

from billiards.config import BALL_RADIUS
from billiards.models import PhysicsEvent
from billiards.state import GameState


Color = tuple[int, int, int]


@dataclass
class VisualEffect:
    """Short-lived gameplay feedback drawn over the table."""

    kind: str
    position: pygame.Vector2
    color: Color
    duration: float
    age: float = 0.0


class VisualEffects:
    """Owns hit, shot, and pocket feedback animation state."""

    MAX_EFFECTS = 48

    def __init__(self) -> None:
        """Create an empty effect list."""
        self._effects: list[VisualEffect] = []

    def clear(self) -> None:
        """Remove all active effects."""
        self._effects.clear()

    def update(self, dt: float) -> None:
        """Advance effect lifetimes."""
        if not self._effects:
            return

        alive: list[VisualEffect] = []
        for effect in self._effects:
            effect.age += dt
            if effect.age < effect.duration:
                alive.append(effect)
        self._effects = alive[-self.MAX_EFFECTS:]

    def spawn(self, kind: str, position: pygame.Vector2, color: Color, duration: float) -> None:
        """Add one visual effect."""
        self._effects.append(
            VisualEffect(
                kind=kind,
                position=position.copy(),
                color=color,
                duration=duration,
            )
        )
        if len(self._effects) > self.MAX_EFFECTS:
            self._effects = self._effects[-self.MAX_EFFECTS:]

    def spawn_shot(self, position: pygame.Vector2) -> None:
        """Spawn feedback for a cue strike."""
        self.spawn("shot", position, (238, 248, 226), 0.28)

    def spawn_for_events(
        self,
        state: GameState,
        events: list[PhysicsEvent],
        number_colors: Mapping[int, Color],
    ) -> None:
        """Create visual feedback from newly emitted physics events."""
        for event in events:
            if event.event_type == "pocketed":
                ball = state.ball_by_number(event.ball_number)
                point = ball.position if ball is not None else None
                self.spawn(
                    "pocket",
                    self._nearest_pocket_position(state, point),
                    self._ball_color(event.ball_number, number_colors),
                    0.54,
                )
            elif event.event_type == "ball_collision" and (
                event.ball_number == 0 or event.other_ball_number == 0
            ):
                position = self._collision_position(state, event)
                if position is not None and not self._has_recent("impact", position, 28.0):
                    self.spawn("impact", position, (238, 248, 226), 0.24)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw all active effects."""
        for effect in self._effects:
            progress = max(0.0, min(1.0, effect.age / max(effect.duration, 1e-6)))
            radius, alpha, width = self._ring_style(effect.kind, progress)
            if alpha <= 0:
                continue

            self._draw_ring(surface, effect.position, radius, (*effect.color, alpha), width)
            if effect.kind == "pocket":
                self._draw_sparkles(surface, effect, progress, alpha)

    @staticmethod
    def _ball_color(ball_number: int, number_colors: Mapping[int, Color]) -> Color:
        """Return feedback color for a ball number."""
        if ball_number == 0:
            return (245, 245, 235)
        return number_colors.get(ball_number, (238, 248, 226))

    def _has_recent(self, kind: str, position: pygame.Vector2, distance: float) -> bool:
        """Return True if a similar effect was just created nearby."""
        distance_sq = distance * distance
        for effect in self._effects:
            if effect.kind != kind or effect.age > 0.08:
                continue
            if (effect.position - position).length_squared() <= distance_sq:
                return True
        return False

    @staticmethod
    def _nearest_pocket_position(state: GameState, point: pygame.Vector2 | None) -> pygame.Vector2:
        """Return nearest pocket center to point, or table center as fallback."""
        if state.table is None:
            return pygame.Vector2(0.0, 0.0)
        if point is None:
            return pygame.Vector2(state.table.play_rect.center)
        return min(
            state.table.pockets,
            key=lambda pocket: (pocket.position - point).length_squared(),
        ).position.copy()

    @staticmethod
    def _collision_position(state: GameState, event: PhysicsEvent) -> pygame.Vector2 | None:
        """Return midpoint for cue-ball collision effects."""
        ball_a = state.ball_by_number(event.ball_number)
        ball_b = state.ball_by_number(event.other_ball_number)
        if ball_a is None or ball_b is None:
            return None
        return (ball_a.position + ball_b.position) * 0.5

    @staticmethod
    def _ring_style(kind: str, progress: float) -> tuple[int, int, int]:
        """Return radius, alpha, and width for an effect kind."""
        if kind == "pocket":
            return int(8 + progress * 38), int((1.0 - progress) * 205), 3
        if kind == "shot":
            return int(BALL_RADIUS + 8 + progress * 20), int((1.0 - progress) * 155), 2
        return int(5 + progress * 15), int((1.0 - progress) * 175), 2

    def _draw_sparkles(self, surface: pygame.Surface, effect: VisualEffect, progress: float, alpha: int) -> None:
        """Draw small deterministic sparkles around a pocketed ball."""
        sparkle_count = 8
        for index in range(sparkle_count):
            angle = (index / sparkle_count) * math.tau + 0.45
            distance = 10.0 + progress * (18.0 + (index % 3) * 6.0)
            center = (
                round(effect.position.x + math.cos(angle) * distance),
                round(effect.position.y + math.sin(angle) * distance),
            )
            radius = max(1, int(4 - progress * 3 + (index % 2)))
            self._draw_dot(surface, center, radius, (*effect.color, max(0, alpha - index * 10)))

    @staticmethod
    def _draw_ring(
        surface: pygame.Surface,
        position: pygame.Vector2,
        radius: int,
        color: tuple[int, int, int, int],
        width: int,
    ) -> None:
        """Draw one animated effect ring."""
        padding = width + 2
        size = max(2, (radius + padding) * 2)
        layer = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(layer, color, (size // 2, size // 2), radius, width=width)
        surface.blit(layer, layer.get_rect(center=(round(position.x), round(position.y))))

    @staticmethod
    def _draw_dot(
        surface: pygame.Surface,
        center: tuple[int, int],
        radius: int,
        color: tuple[int, int, int, int],
    ) -> None:
        """Draw one tiny alpha dot."""
        if color[3] <= 0:
            return
        padding = 2
        size = max(2, (radius + padding) * 2)
        layer = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(layer, color, (size // 2, size // 2), radius)
        surface.blit(layer, layer.get_rect(center=center))
