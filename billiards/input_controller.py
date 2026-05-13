"""Input parsing for gameplay controls."""

from __future__ import annotations

from dataclasses import dataclass

import pygame


@dataclass
class InputIntent:
    """Represents interpreted user input for one event."""

    request_shot: bool = False
    force_delta: float = 0.0


class InputController:
    """Parses gameplay events into simple input intents."""

    FORCE_STEP_WHEEL = 75.0

    def handle_gameplay_event(self, event: pygame.event.Event) -> InputIntent:
        """Convert gameplay events into aiming/shot intent."""
        intent = InputIntent()

        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_SPACE, pygame.K_RETURN):
                intent.request_shot = True
        elif event.type == pygame.MOUSEWHEEL:
            intent.force_delta = float(event.y) * self.FORCE_STEP_WHEEL

        return intent

    def aim_from_mouse(self, cue_ball_pos: pygame.Vector2, mouse_pos: tuple[int, int]) -> pygame.Vector2 | None:
        """Build normalized aim direction from current mouse coordinates."""
        pull_vector = pygame.Vector2(mouse_pos[0], mouse_pos[1]) - cue_ball_pos
        if pull_vector.length_squared() <= 1e-8:
            return None
        return pull_vector.normalize()
