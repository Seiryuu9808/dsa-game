"""Rendering for gameplay scenes."""

from __future__ import annotations

import math
import os

import pygame

from billiards.config import (
    BACKGROUND_COLOR,
    PHYSICS_DT,
)
from billiards.models import Ball
from billiards.state import GameState


class GameRenderer:
    """Draws the in-game scene to the provided surface."""

    BALL_PHASE_BUCKETS = 48

    def __init__(self, surface: pygame.Surface) -> None:
        """Initialize renderer resources and fonts."""
        self.surface = surface
        self.ui_font = self._load_font("Bangers-Regular.ttf", 28, fallback_name="segoeui")
        self.small_font = self._load_font("Bangers-Regular.ttf", 21, fallback_name="consolas")
        self.ball_font = self._load_font("Bungee-Regular.ttf", 12, fallback_name="arial", fallback_bold=True)
        self.player_font = self._load_font("Bungee-Regular.ttf", 13, fallback_name="segoeui", fallback_bold=True)
        self.status_font = pygame.font.SysFont("segoeui", 17, bold=True)
        self.winner_font = pygame.font.SysFont("segoeui", 44, bold=True)
        self.banner_font = pygame.font.SysFont("consolas", 22, bold=True)
        self.mini_ball_font = pygame.font.SysFont("arial", 8, bold=True)

        self.rail_color = (122, 69, 31)
        self.rail_dark = (72, 38, 18)
        self.rail_inner = (50, 25, 13)
        self.cloth_color = (12, 104, 73)
        self.cloth_highlight = (35, 148, 111)
        self.cloth_shadow = (8, 70, 55)
        self.pocket_color = (6, 7, 7)
        self.cue_color = (217, 178, 123)
        self.cue_tip_color = (46, 80, 116)
        self.guide_color = (225, 246, 240)
        self.white = (245, 245, 245)
        self.black = (22, 22, 22)

        self.number_colors = {
            1: (240, 210, 67),
            2: (57, 97, 190),
            3: (193, 54, 44),
            4: (117, 63, 171),
            5: (223, 131, 39),
            6: (45, 150, 81),
            7: (129, 42, 37),
            8: (36, 36, 36),
            9: (240, 210, 67),
            10: (57, 97, 190),
            11: (193, 54, 44),
            12: (117, 63, 171),
            13: (223, 131, 39),
            14: (45, 150, 81),
            15: (129, 42, 37),
        }

        self._roll_phase: dict[int, float] = {}
        self._last_roll_update_ms = pygame.time.get_ticks()
        self._table_cache: pygame.Surface | None = None
        self._table_cache_key: tuple[int, ...] | None = None
        self._ball_sprite_cache: dict[tuple[int, int, int], pygame.Surface] = {}
        self._ball_shadow_cache: dict[int, pygame.Surface] = {}
        self._alpha_circle_cache: dict[tuple[int, tuple[int, int, int, int], int], pygame.Surface] = {}
        self._text_cache: dict[tuple[int, str, tuple[int, int, int]], pygame.Surface] = {}
        self._mini_ball_cache: dict[tuple[int, int, bool], pygame.Surface] = {}

    def _load_font(
        self,
        file_name: str,
        size: int,
        fallback_name: str,
        fallback_bold: bool = False,
    ) -> pygame.font.Font:
        """Load bundled font asset with safe fallback."""
        project_root = os.path.dirname(os.path.dirname(__file__))
        font_path = os.path.join(project_root, "assets", "fonts", file_name)
        if os.path.exists(font_path):
            return pygame.font.Font(font_path, size)
        return pygame.font.SysFont(fallback_name, size, bold=fallback_bold)

    def _update_roll_state(self, state: GameState) -> None:
        """Advance per-ball rolling phase from current velocity."""
        now = pygame.time.get_ticks()
        dt = max(0.0, min((now - self._last_roll_update_ms) / 1000.0, 0.05))
        self._last_roll_update_ms = now

        for ball in state.balls:
            phase = self._roll_phase.get(ball.number, 0.0)
            if not ball.pocketed:
                speed = ball.velocity.length()
                phase = (phase + (speed / max(ball.radius, 1.0)) * dt * 1.25) % math.tau
            self._roll_phase[ball.number] = phase

    def _lerp_color(
        self,
        start: tuple[int, int, int],
        end: tuple[int, int, int],
        amount: float,
    ) -> tuple[int, int, int]:
        """Blend two RGB colors."""
        amount = max(0.0, min(1.0, amount))
        return (
            int(start[0] + (end[0] - start[0]) * amount),
            int(start[1] + (end[1] - start[1]) * amount),
            int(start[2] + (end[2] - start[2]) * amount),
        )

    def _draw_background(self, target: pygame.Surface) -> None:
        """Draw a muted room backdrop behind the table."""
        height = target.get_height()
        top = (19, 31, 32)
        bottom = (31, 38, 28)
        for y in range(height):
            color = self._lerp_color(top, bottom, y / max(1, height - 1))
            pygame.draw.line(target, color, (0, y), (target.get_width(), y))

        vignette = pygame.Surface(target.get_size(), pygame.SRCALPHA)
        pygame.draw.ellipse(
            vignette,
            (0, 0, 0, 92),
            pygame.Rect(-130, -95, target.get_width() + 260, target.get_height() + 190),
            width=90,
        )
        target.blit(vignette, (0, 0))

    def _draw_soft_shadow(self, target: pygame.Surface, rect: pygame.Rect, alpha: int = 80) -> None:
        """Draw a layered soft rectangle shadow."""
        shadow = pygame.Surface(target.get_size(), pygame.SRCALPHA)
        for index in range(5):
            shadow_rect = rect.inflate(26 + index * 18, 20 + index * 16).move(0, 8 + index * 2)
            layer_alpha = max(0, alpha - index * 15)
            pygame.draw.rect(shadow, (0, 0, 0, layer_alpha), shadow_rect, border_radius=28 + index * 3)
        target.blit(shadow, (0, 0))

    def _draw_table_static(self, state: GameState) -> pygame.Surface:
        """Build the cached static table and room artwork."""
        cache = pygame.Surface(self.surface.get_size()).convert()
        self._draw_background(cache)

        if state.table is None:
            return cache

        outer = state.table.outer_rect
        play = state.table.play_rect
        self._draw_soft_shadow(cache, outer)

        pygame.draw.rect(cache, self.rail_dark, outer.inflate(8, 8), border_radius=28)
        pygame.draw.rect(cache, self.rail_color, outer, border_radius=24)

        rail_gloss = pygame.Surface(outer.size, pygame.SRCALPHA)
        for y in range(outer.height):
            amount = y / max(1, outer.height - 1)
            color = self._lerp_color((166, 96, 44), (85, 44, 22), amount)
            pygame.draw.line(rail_gloss, (*color, 155), (0, y), (outer.width, y))
        cache.blit(rail_gloss, outer.topleft)

        for offset in range(8, outer.width, 88):
            x = outer.left + offset
            pygame.draw.line(cache, (92, 45, 20), (x, outer.top + 7), (x + 50, outer.top + 18), 1)
            pygame.draw.line(cache, (171, 100, 47), (x - 18, outer.bottom - 17), (x + 42, outer.bottom - 7), 1)

        inner_rail = outer.inflate(-22, -22)
        pygame.draw.rect(cache, self.rail_inner, inner_rail, border_radius=18)

        cloth = pygame.Surface(play.size, pygame.SRCALPHA)
        for y in range(play.height):
            amount = y / max(1, play.height - 1)
            color = self._lerp_color(self.cloth_highlight, self.cloth_shadow, amount)
            pygame.draw.line(cloth, (*color, 255), (0, y), (play.width, y))

        highlight = pygame.Surface(play.size, pygame.SRCALPHA)
        pygame.draw.ellipse(
            highlight,
            (78, 205, 161, 34),
            pygame.Rect(int(play.width * 0.06), int(play.height * 0.04), int(play.width * 0.74), int(play.height * 0.70)),
        )
        cloth.blit(highlight, (0, 0))

        texture = pygame.Surface(play.size, pygame.SRCALPHA)
        for x in range(18, play.width, 44):
            pygame.draw.line(texture, (255, 255, 255, 10), (x, 0), (x - 80, play.height), 1)
        for y in range(24, play.height, 48):
            pygame.draw.line(texture, (0, 0, 0, 14), (0, y), (play.width, y + 18), 1)
        cloth.blit(texture, (0, 0))

        cloth_mask = pygame.Surface(play.size, pygame.SRCALPHA)
        pygame.draw.rect(cloth_mask, (255, 255, 255, 255), cloth_mask.get_rect(), border_radius=12)
        cloth.blit(cloth_mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        cache.blit(cloth, play.topleft)
        pygame.draw.rect(cache, (9, 60, 49), play, width=4, border_radius=12)
        pygame.draw.rect(cache, (66, 174, 132), play.inflate(-10, -10), width=1, border_radius=8)

        marks = pygame.Surface(cache.get_size(), pygame.SRCALPHA)
        head_x = int(play.left + play.width * 0.25)
        foot_x = int(play.left + play.width * 0.75)
        pygame.draw.line(marks, (225, 246, 230, 88), (head_x, play.top + 16), (head_x, play.bottom - 16), 1)
        pygame.draw.line(marks, (225, 246, 230, 88), (foot_x, play.top + 16), (foot_x, play.bottom - 16), 1)
        pygame.draw.circle(marks, (225, 246, 230, 128), (head_x, play.centery), 3)
        pygame.draw.circle(marks, (225, 246, 230, 128), (foot_x, play.centery), 3)
        cache.blit(marks, (0, 0))

        self._draw_diamonds(cache, outer)
        self._draw_pockets(cache, state)
        return cache

    def _draw_diamonds(self, target: pygame.Surface, outer: pygame.Rect) -> None:
        """Draw rail sight marks."""
        diamond_color = (240, 222, 168)
        shadow = (77, 43, 22)
        for step in (0.125, 0.25, 0.375, 0.625, 0.75, 0.875):
            x = int(outer.left + outer.width * step)
            for y in (outer.top + 14, outer.bottom - 14):
                points = [(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)]
                pygame.draw.polygon(target, shadow, [(px + 1, py + 1) for px, py in points])
                pygame.draw.polygon(target, diamond_color, points)

        for step in (0.25, 0.5, 0.75):
            y = int(outer.top + outer.height * step)
            for x in (outer.left + 14, outer.right - 14):
                points = [(x, y - 5), (x + 5, y), (x, y + 5), (x - 5, y)]
                pygame.draw.polygon(target, shadow, [(px + 1, py + 1) for px, py in points])
                pygame.draw.polygon(target, diamond_color, points)

    def _draw_pockets(self, target: pygame.Surface, state: GameState) -> None:
        """Draw layered pockets that sink into the rails."""
        if state.table is None:
            return

        for pocket in state.table.pockets:
            center = (int(pocket.position.x), int(pocket.position.y))
            radius = int(pocket.radius)
            pygame.draw.circle(target, (32, 34, 34), center, radius + 12)
            pygame.draw.circle(target, (5, 6, 6), center, radius + 4)
            pygame.draw.circle(target, self.pocket_color, center, radius)
            pygame.draw.circle(target, (58, 58, 58), center, radius + 1, width=2)
            pygame.draw.circle(target, (0, 0, 0), (center[0] + 4, center[1] + 5), max(4, radius - 7))

    def _draw_ball_body(self, ball_number: int, color: tuple[int, int, int], radius: int, roll_phase: float) -> pygame.Surface:
        """Render one ball surface with rolling visual cues."""
        diameter = radius * 2
        center = (radius, radius)
        ball_surface = pygame.Surface((diameter, diameter), pygame.SRCALPHA)

        if ball_number == 0:
            pygame.draw.circle(ball_surface, self.white, center, radius)
            seam_shift = int(math.sin(roll_phase) * radius * 0.35)
            seam_rect = pygame.Rect(
                int(radius * 0.24),
                int(radius * 0.75 + seam_shift * 0.35),
                int(radius * 1.52),
                max(2, int(radius * 0.24)),
            )
            pygame.draw.ellipse(ball_surface, (150, 150, 150, 88), seam_rect, 2)
        elif 9 <= ball_number <= 15:
            pygame.draw.circle(ball_surface, self.white, center, radius)
            stripe = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
            swing = int(math.sin(roll_phase) * radius * 0.36)
            stripe_h = max(4, int(radius * 0.92 + abs(math.cos(roll_phase)) * radius * 0.32))
            stripe_rect = pygame.Rect(0, radius - stripe_h // 2 + swing, diameter, stripe_h)
            pygame.draw.rect(stripe, color, stripe_rect)
            clip_mask = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
            pygame.draw.circle(clip_mask, (255, 255, 255, 255), center, radius)
            stripe.blit(clip_mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            ball_surface.blit(stripe, (0, 0))
        else:
            pygame.draw.circle(ball_surface, color, center, radius)
            seam_shift = int(math.sin(roll_phase) * radius * 0.4)
            seam_rect = pygame.Rect(
                int(radius * 0.18),
                int(radius * 0.86 + seam_shift * 0.3),
                int(radius * 1.64),
                max(2, int(radius * 0.28 + abs(math.cos(roll_phase)) * radius * 0.12)),
            )
            pygame.draw.ellipse(ball_surface, (0, 0, 0, 62), seam_rect, 2)

        shade = pygame.Surface((diameter, diameter), pygame.SRCALPHA)
        pygame.draw.circle(shade, (0, 0, 0, 76), (int(radius * 1.22), int(radius * 1.25)), radius)
        pygame.draw.circle(shade, (0, 0, 0, 0), (int(radius * 0.72), int(radius * 0.68)), int(radius * 0.95))
        ball_surface.blit(shade, (0, 0))

        hx = int(radius * 0.58 + math.cos(roll_phase) * radius * 0.18)
        hy = int(radius * 0.48 - math.sin(roll_phase) * radius * 0.12)
        pygame.draw.circle(ball_surface, (255, 255, 255, 95), (hx, hy), max(2, radius // 3))
        pygame.draw.circle(ball_surface, (255, 255, 255, 58), (hx - 1, hy - 1), max(1, radius // 5))
        pygame.draw.circle(ball_surface, (8, 8, 8), center, radius, width=1)
        return ball_surface

    def _render_text_cached(
        self,
        font: pygame.font.Font,
        text: str,
        color: tuple[int, int, int],
    ) -> pygame.Surface:
        """Render text once and reuse the surface while the font/text/color match."""
        key = (id(font), text, color)
        cached = self._text_cache.get(key)
        if cached is None:
            cached = font.render(text, True, color).convert_alpha()
            self._text_cache[key] = cached
        return cached

    def _phase_bucket(self, roll_phase: float) -> int:
        """Quantize rolling animation enough to cache sprites while staying fluid."""
        normalized = (roll_phase % math.tau) / math.tau
        return int(normalized * self.BALL_PHASE_BUCKETS) % self.BALL_PHASE_BUCKETS

    def _ball_sprite_surface(self, ball: Ball, radius: int, roll_phase: float) -> pygame.Surface:
        """Return a cached rendered ball sprite for the current rolling phase."""
        phase_bucket = self._phase_bucket(roll_phase)
        key = (ball.number, radius, phase_bucket)
        cached = self._ball_sprite_cache.get(key)
        if cached is not None:
            return cached

        color = self.number_colors.get(ball.number, self.white)
        phase = (phase_bucket / self.BALL_PHASE_BUCKETS) * math.tau
        sprite = self._draw_ball_body(ball.number, color, radius, phase)

        if ball.number != 0:
            center = (radius, radius)
            pygame.draw.circle(sprite, self.white, center, max(3, radius // 2))
            pygame.draw.circle(sprite, (13, 13, 13), center, max(3, radius // 2), width=1)
            label = self._render_text_cached(self.ball_font, str(ball.number), self.black)
            sprite.blit(label, label.get_rect(center=center))

        sprite = sprite.convert_alpha()
        self._ball_sprite_cache[key] = sprite
        return sprite

    def _ball_shadow_surface(self, radius: int) -> pygame.Surface:
        """Return a cached shadow sprite for balls of this radius."""
        cached = self._ball_shadow_cache.get(radius)
        if cached is not None:
            return cached

        shadow = pygame.Surface((radius * 3, radius * 3), pygame.SRCALPHA)
        pygame.draw.ellipse(
            shadow,
            (0, 0, 0, 82),
            pygame.Rect(radius // 3, radius, radius * 2, max(4, radius)),
        )
        shadow = shadow.convert_alpha()
        self._ball_shadow_cache[radius] = shadow
        return shadow

    def _alpha_circle_surface(
        self,
        radius: int,
        color: tuple[int, int, int, int],
        width: int = 0,
    ) -> pygame.Surface:
        """Return a cached alpha circle or ring surface."""
        key = (radius, color, width)
        cached = self._alpha_circle_cache.get(key)
        if cached is not None:
            return cached

        padding = max(2, width + 1)
        size = (radius + padding) * 2
        surface = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(surface, color, (size // 2, size // 2), radius, width=width)
        surface = surface.convert_alpha()
        self._alpha_circle_cache[key] = surface
        return surface

    def _blit_alpha_circle(
        self,
        center: tuple[int, int],
        radius: int,
        color: tuple[int, int, int, int],
        width: int = 0,
    ) -> None:
        """Draw a cached alpha circle centered on the main surface."""
        surface = self._alpha_circle_surface(radius, color, width)
        self.surface.blit(surface, surface.get_rect(center=center))

    def draw_table(self, state: GameState) -> None:
        """Draw table geometry, rails, and pockets."""
        if state.table is None:
            self.surface.fill(BACKGROUND_COLOR)
            return

        key = (
            self.surface.get_width(),
            self.surface.get_height(),
            state.table.outer_rect.left,
            state.table.outer_rect.top,
            state.table.outer_rect.width,
            state.table.outer_rect.height,
            state.table.play_rect.left,
            state.table.play_rect.top,
            state.table.play_rect.width,
            state.table.play_rect.height,
        )
        if self._table_cache is None or self._table_cache_key != key:
            self._table_cache = self._draw_table_static(state)
            self._table_cache_key = key
        self.surface.blit(self._table_cache, (0, 0))

    def draw_balls(self, state: GameState) -> None:
        """Draw all active balls and labels."""
        self._update_roll_state(state)

        for ball in state.balls:
            if ball.pocketed:
                continue

            center = (round(ball.position.x), round(ball.position.y))
            radius = int(ball.radius)
            roll_phase = self._roll_phase.get(ball.number, 0.0)

            shadow = self._ball_shadow_surface(radius)
            self.surface.blit(shadow, (center[0] - radius, center[1] - radius // 2))

            ball_surface = self._ball_sprite_surface(ball, radius, roll_phase)
            self.surface.blit(ball_surface, (center[0] - radius, center[1] - radius))

    def draw_shot_preview(self, state: GameState) -> None:
        """Draw predicted cue, object-ball, and cue-deflection paths."""
        cue_ball = state.cue_ball()
        if cue_ball is None or cue_ball.pocketed or state.table is None:
            return

        direction = state.cue.aim_direction
        if direction.length_squared() <= 1e-8:
            return
        direction = direction.normalize()

        collision = self._first_aim_collision(state, cue_ball, direction)
        if collision is None:
            end = self._ray_to_rail_end(state, cue_ball.position, direction, cue_ball.radius)
            self._draw_dashed_line(cue_ball.position, end, (205, 224, 218), 1)
            return

        target, cue_hit_position, object_direction = collision
        physics_dirs = self._physics_contact_directions(cue_ball, target, direction, state.cue.force, cue_hit_position)
        cue_after: pygame.Vector2 | None = None
        if physics_dirs is not None:
            object_direction, cue_after = physics_dirs

        guide_color = (205, 224, 218)

        self._draw_dashed_line(cue_ball.position, cue_hit_position, guide_color, 1)
        pygame.draw.circle(
            self.surface,
            guide_color,
            (int(cue_hit_position.x), int(cue_hit_position.y)),
            3,
        )

        target_end = self._ray_to_rail_end(state, target.position, object_direction, target.radius)
        self._draw_prediction_arrow(target.position, target_end, guide_color)

        if cue_after is None:
            normal_speed = direction.dot(object_direction)
            cue_after = direction - object_direction * normal_speed

        if cue_after is not None and cue_after.length_squared() > 0.015:
            cue_after = cue_after.normalize()
            cue_end = self._ray_to_rail_end(state, cue_hit_position, cue_after, cue_ball.radius)
            cue_distance = min(18.0, (cue_end - cue_hit_position).length())
            cue_end = cue_hit_position + cue_after * cue_distance
            self._draw_prediction_arrow(cue_hit_position, cue_end, guide_color)

    def _physics_contact_directions(
        self,
        cue_ball: Ball,
        target: Ball,
        direction: pygame.Vector2,
        force: float,
        cue_hit_position: pygame.Vector2,
    ) -> tuple[pygame.Vector2, pygame.Vector2 | None] | None:
        """Return cheap analytic post-contact preview directions."""
        if force <= 0.0:
            return None

        solver_contact_position = self._solver_contact_position(
            cue_ball=cue_ball,
            direction=direction,
            force=force,
            cue_hit_position=cue_hit_position,
        )
        object_direction = target.position - solver_contact_position
        if object_direction.length_squared() <= 1e-8:
            return None

        object_direction = object_direction.normalize()
        cue_after = direction - object_direction * direction.dot(object_direction)
        return (
            object_direction,
            cue_after.normalize() if cue_after.length_squared() > 0.015 else None,
        )

    @staticmethod
    def _solver_contact_position(
        cue_ball: Ball,
        direction: pygame.Vector2,
        force: float,
        cue_hit_position: pygame.Vector2,
    ) -> pygame.Vector2:
        """Approximate the slightly-overlapped contact used by fixed-step physics."""
        hit_distance = (cue_hit_position - cue_ball.position).length()
        if hit_distance <= 1e-6 or force <= 0.0:
            return cue_hit_position

        max_travel = max(1e-3, cue_ball.radius * 0.5)
        substeps = max(1, math.ceil((force * PHYSICS_DT) / max_travel))
        substep_travel = max(1e-3, force * (PHYSICS_DT / substeps))
        solver_distance = math.ceil(hit_distance / substep_travel) * substep_travel
        solver_distance = min(solver_distance, hit_distance + cue_ball.radius * 0.42)
        return cue_ball.position + direction.normalize() * solver_distance

    def _first_aim_collision(
        self,
        state: GameState,
        cue_ball: Ball,
        direction: pygame.Vector2,
    ) -> tuple[Ball, pygame.Vector2, pygame.Vector2] | None:
        """Return first object-ball hit along the cue-center ray."""
        if state.table is None:
            return None

        rail_end = self._ray_to_rail_end(state, cue_ball.position, direction, cue_ball.radius)
        max_distance = (rail_end - cue_ball.position).length()
        nearest: tuple[float, Ball, pygame.Vector2, pygame.Vector2] | None = None

        for ball in state.active_balls():
            if ball.number == 0:
                continue

            hit_distance = self._ray_ball_hit_distance(cue_ball.position, direction, ball, cue_ball.radius)
            if hit_distance is None or hit_distance >= max_distance:
                continue

            cue_hit_position = cue_ball.position + direction * hit_distance
            object_direction = ball.position - cue_hit_position
            if object_direction.length_squared() <= 1e-8:
                continue
            object_direction = object_direction.normalize()

            if nearest is None or hit_distance < nearest[0]:
                nearest = (hit_distance, ball, cue_hit_position, object_direction)

        if nearest is None:
            return None

        _, ball, cue_hit_position, object_direction = nearest
        return ball, cue_hit_position, object_direction

    @staticmethod
    def _ray_ball_hit_distance(
        origin: pygame.Vector2,
        direction: pygame.Vector2,
        ball: Ball,
        cue_radius: float,
    ) -> float | None:
        """Return cue-center travel distance to first ball contact."""
        to_ball = ball.position - origin
        projection = to_ball.dot(direction)
        if projection <= 0.0:
            return None

        closest = origin + direction * projection
        clearance = cue_radius + ball.radius
        miss_sq = (ball.position - closest).length_squared()
        if miss_sq > clearance * clearance:
            return None

        offset = math.sqrt(max(0.0, clearance * clearance - miss_sq))
        hit_distance = projection - offset
        if hit_distance <= 1e-6:
            return None
        return hit_distance

    def _ray_to_rail_end(
        self,
        state: GameState,
        origin: pygame.Vector2,
        direction: pygame.Vector2,
        radius: float,
    ) -> pygame.Vector2:
        """Return where a moving ball center reaches the next cushion."""
        if state.table is None:
            return origin + direction * 300.0

        rect = state.table.play_rect
        distances: list[float] = []
        if direction.x < -1e-8:
            distances.append((rect.left + radius - origin.x) / direction.x)
        elif direction.x > 1e-8:
            distances.append((rect.right - radius - origin.x) / direction.x)

        if direction.y < -1e-8:
            distances.append((rect.top + radius - origin.y) / direction.y)
        elif direction.y > 1e-8:
            distances.append((rect.bottom - radius - origin.y) / direction.y)

        positive = [distance for distance in distances if distance > 1e-6]
        if not positive:
            return origin + direction * 300.0
        return origin + direction * min(positive)

    def _draw_prediction_arrow(
        self,
        start: pygame.Vector2,
        end: pygame.Vector2,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a compact prediction arrow."""
        length = (end - start).length()
        if length <= 6.0:
            return
        direction = (end - start).normalize()
        draw_end = start + direction * min(length, 22.0)
        self._draw_dashed_line(start, draw_end, color, 1)
        self._draw_arrow_head(draw_end, direction, color)

    def _draw_dashed_line(
        self,
        start: pygame.Vector2,
        end: pygame.Vector2,
        color: tuple[int, int, int],
        width: int,
    ) -> None:
        """Draw a smooth anti-aliased guide line."""
        segment = end - start
        length = segment.length()
        if length <= 1e-6:
            return

        direction = segment.normalize()
        normal = pygame.Vector2(-direction.y, direction.x)
        line_width = max(1, width)

        def as_point(point: pygame.Vector2) -> tuple[float, float]:
            return (point.x, point.y)

        shadow = (68, 88, 82)
        pygame.draw.aaline(self.surface, shadow, as_point(start + normal), as_point(end + normal))
        if line_width > 1:
            pygame.draw.line(
                self.surface,
                color,
                (round(start.x), round(start.y)),
                (round(end.x), round(end.y)),
                width=line_width,
            )
        pygame.draw.aaline(self.surface, color, as_point(start), as_point(end))
        pygame.draw.aaline(self.surface, (238, 252, 246), as_point(start - normal * 0.35), as_point(end - normal * 0.35))

    def _draw_arrow_head(
        self,
        tip: pygame.Vector2,
        direction: pygame.Vector2,
        color: tuple[int, int, int],
    ) -> None:
        """Draw a small arrow head for a prediction path."""
        normal = pygame.Vector2(-direction.y, direction.x)
        points = [
            tip,
            tip - direction * 7.0 + normal * 3.0,
            tip - direction * 7.0 - normal * 3.0,
        ]
        pygame.draw.polygon(self.surface, color, [(int(point.x), int(point.y)) for point in points])

    def _draw_cue_shadow(
        self,
        shaft_points: list[pygame.Vector2],
        butt: pygame.Vector2,
        tip: pygame.Vector2,
        shadow_offset: pygame.Vector2,
    ) -> None:
        """Draw the cue shadow on a small temporary layer around the cue."""
        shadow_points = [point + shadow_offset for point in shaft_points]
        line_start = butt + shadow_offset
        line_end = tip + shadow_offset
        bounds_points = [*shadow_points, line_start, line_end]
        padding = 14

        left = math.floor(min(point.x for point in bounds_points)) - padding
        top = math.floor(min(point.y for point in bounds_points)) - padding
        right = math.ceil(max(point.x for point in bounds_points)) + padding
        bottom = math.ceil(max(point.y for point in bounds_points)) + padding

        layer = pygame.Surface((max(1, right - left), max(1, bottom - top)), pygame.SRCALPHA)

        def local(point: pygame.Vector2) -> tuple[int, int]:
            return (round(point.x - left), round(point.y - top))

        pygame.draw.polygon(layer, (0, 0, 0, 72), [local(point) for point in shadow_points])
        pygame.draw.line(layer, (0, 0, 0, 58), local(line_start), local(line_end), width=10)
        self.surface.blit(layer, (left, top))

    def draw_cue(self, state: GameState) -> None:
        """Draw the aiming guide and a polished cue stick."""
        cue_ball = state.cue_ball()
        if cue_ball is None or cue_ball.pocketed:
            return

        direction = state.cue.aim_direction
        if direction.length_squared() <= 1e-8:
            return
        direction = direction.normalize()

        force_ratio = (state.cue.force - state.cue.min_force) / max(1.0, (state.cue.max_force - state.cue.min_force))
        force_ratio = max(0.0, min(1.0, force_ratio))
        ball_center = cue_ball.position
        normal = pygame.Vector2(-direction.y, direction.x)

        if state.ball_in_hand:
            center = (round(ball_center.x), round(ball_center.y))
            self._blit_alpha_circle(center, int(cue_ball.radius + 17), (99, 224, 151, 44))
            self._blit_alpha_circle(center, int(cue_ball.radius + 12), (99, 224, 151, 190), width=2)

        pullback = 18.0 + force_ratio * 44.0
        tip = ball_center - direction * (cue_ball.radius + 8.0 + pullback)
        butt = tip - direction * 270.0
        handle_end = butt + direction * 86.0
        shaft_end = tip - direction * 12.0

        def as_point(point: pygame.Vector2) -> tuple[int, int]:
            return (int(point.x), int(point.y))

        shadow_offset = pygame.Vector2(3.0, 4.0)
        shaft_points = [
            butt + normal * 7.5,
            shaft_end + normal * 3.2,
            tip + normal * 2.2,
            tip - normal * 2.2,
            shaft_end - normal * 3.2,
            butt - normal * 7.5,
        ]
        self._draw_cue_shadow(shaft_points, butt, tip, shadow_offset)

        pygame.draw.polygon(self.surface, (226, 184, 119), [as_point(point) for point in shaft_points])
        pygame.draw.polygon(
            self.surface,
            (95, 51, 29),
            [
                as_point(butt + normal * 8.4),
                as_point(handle_end + normal * 5.8),
                as_point(handle_end - normal * 5.8),
                as_point(butt - normal * 8.4),
            ],
        )
        pygame.draw.line(self.surface, (246, 219, 165), as_point(handle_end), as_point(shaft_end), width=3)
        pygame.draw.line(self.surface, (165, 98, 54), as_point(butt), as_point(handle_end), width=3)

        for offset in (18.0, 28.0):
            band_center = butt + direction * offset
            pygame.draw.line(
                self.surface,
                (231, 206, 138),
                as_point(band_center + normal * 7.2),
                as_point(band_center - normal * 7.2),
                width=2,
            )

        glow_alpha = int(26 + force_ratio * 54)
        glow_radius = int(6 + force_ratio * 8)
        self._blit_alpha_circle(as_point(tip + direction * 2.0), glow_radius, (244, 226, 158, glow_alpha))

        ferrule_start = tip - direction * 13.0
        pygame.draw.line(self.surface, (232, 232, 216), as_point(ferrule_start), as_point(tip - direction * 3.0), width=5)
        pygame.draw.line(
            self.surface,
            self.cue_tip_color,
            as_point(tip - direction * 4.0),
            as_point(tip + direction * 1.5),
            width=5,
        )
        pygame.draw.circle(self.surface, (50, 29, 20), as_point(butt), 6)

    def draw_hud(self, state: GameState, message: str = "") -> None:
        """Draw a compact pool-style score HUD."""
        if not state.players:
            return

        left_rect = pygame.Rect(18, 6, 410, 60)
        right_rect = pygame.Rect(self.surface.get_width() - 428, 6, 410, 60)
        center_rect = pygame.Rect((self.surface.get_width() - 320) // 2, 8, 320, 56)

        self._draw_player_score_card(state, 0, left_rect, align_right=False)
        self._draw_player_score_card(state, 1, right_rect, align_right=True)
        self._draw_center_status(state, center_rect, message)

    def draw_winner_banner(self, state: GameState) -> None:
        """Draw the finished-rack overlay."""
        if state.winner_index is None or not (0 <= state.winner_index < len(state.players)):
            return

        winner = state.players[state.winner_index].name
        rect = pygame.Rect(0, 0, 520, 150)
        rect.center = (self.surface.get_width() // 2, self.surface.get_height() // 2)

        dim = pygame.Surface(self.surface.get_size(), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 92))
        self.surface.blit(dim, (0, 0))

        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, (7, 14, 17, 232), panel.get_rect(), border_radius=18)
        pygame.draw.rect(panel, (242, 225, 164, 198), panel.get_rect(), width=2, border_radius=18)
        pygame.draw.rect(panel, (93, 221, 151, 42), panel.get_rect().inflate(-10, -10), border_radius=14)
        self.surface.blit(panel, rect.topleft)

        title = self._render_text_cached(self.winner_font, f"{winner} wins", (238, 246, 232))
        self.surface.blit(title, title.get_rect(center=(rect.centerx, rect.y + 55)))

        subtitle = self._render_text_cached(self.banner_font, "R to run it back   ESC for options", (218, 231, 218))
        self.surface.blit(subtitle, subtitle.get_rect(center=(rect.centerx, rect.y + 104)))

    def draw_ball_in_hand_preview(
        self,
        state: GameState,
        mouse_pos: tuple[int, int],
        valid_position: bool,
    ) -> None:
        """Draw cue-ball placement feedback."""
        if not state.ball_in_hand or state.current_player().is_cpu:
            return

        cue_ball = state.ball_by_number(0)
        if cue_ball is None:
            return

        color = (97, 224, 149) if valid_position else (238, 94, 82)
        radius = int(cue_ball.radius)
        mouse_center = (round(mouse_pos[0]), round(mouse_pos[1]))
        cue_center = (round(cue_ball.position.x), round(cue_ball.position.y))
        self._blit_alpha_circle(mouse_center, radius + 13, (*color, 40))
        self._blit_alpha_circle(mouse_center, radius + 7, (*color, 180), width=2)
        self._blit_alpha_circle(mouse_center, radius, (245, 245, 235, 170))
        self._blit_alpha_circle(cue_center, radius + 9, (*color, 225), width=2)

    def _draw_player_score_card(
        self,
        state: GameState,
        player_index: int,
        rect: pygame.Rect,
        align_right: bool,
    ) -> None:
        """Draw one player's compact score card and remaining balls."""
        if player_index >= len(state.players):
            return

        player = state.players[player_index]
        active = player_index == state.current_player_index and state.winner_index is None
        accent = (93, 221, 151) if active else (97, 157, 220)
        surface = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(surface, (8, 12, 15, 188), surface.get_rect(), border_radius=12)
        pygame.draw.rect(surface, (*accent, 205 if active else 120), surface.get_rect(), width=2, border_radius=12)
        if active:
            pygame.draw.rect(surface, (*accent, 46), surface.get_rect().inflate(-6, -6), border_radius=9)
        self.surface.blit(surface, rect.topleft)

        avatar_center_x = rect.right - 31 if align_right else rect.left + 31
        avatar_center = (avatar_center_x, rect.centery)
        pygame.draw.circle(self.surface, (11, 16, 18), avatar_center, 22)
        pygame.draw.circle(self.surface, accent, avatar_center, 22, width=2)
        initial = player.name[:1].upper() if player.name else "P"
        initial_text = self._render_text_cached(self.player_font, initial, (238, 246, 232))
        self.surface.blit(initial_text, initial_text.get_rect(center=avatar_center))

        text_x = rect.left + 66 if not align_right else rect.left + 18
        name_width = rect.width - 132
        name_text = self._trimmed_text(player.name, self.player_font, name_width, (238, 246, 232))
        name_y = rect.y + 7
        if align_right:
            self.surface.blit(name_text, (rect.right - 66 - name_text.get_width(), name_y))
        else:
            self.surface.blit(name_text, (text_x, name_y))

        group = player.group or "open"
        group_text = self._render_text_cached(self.status_font, group.title(), (174, 199, 188))
        group_y = rect.y + 32
        if align_right:
            self.surface.blit(group_text, (rect.right - 66 - group_text.get_width(), group_y))
        else:
            self.surface.blit(group_text, (text_x, group_y))

        numbers = self._player_display_numbers(state, player_index)
        self._draw_remaining_ball_slots(state, numbers, rect, align_right)

    def _draw_center_status(self, state: GameState, rect: pygame.Rect, message: str) -> None:
        """Draw compact status and power meter between player cards."""
        surface = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(surface, (7, 11, 14, 180), surface.get_rect(), border_radius=14)
        pygame.draw.rect(surface, (226, 240, 226, 96), surface.get_rect(), width=1, border_radius=14)
        self.surface.blit(surface, rect.topleft)

        if state.winner_index is not None and 0 <= state.winner_index < len(state.players):
            status = f"{state.players[state.winner_index].name} wins"
        elif state.ball_in_hand:
            status = message or "Ball in hand - right click"
        else:
            status = message or (state.mode if state.mode is not None else "Ready")

        status_text = self._trimmed_text(status, self.status_font, rect.width - 28, (238, 246, 232))
        self.surface.blit(status_text, status_text.get_rect(center=(rect.centerx, rect.y + 18)))

        force_ratio = (state.cue.force - state.cue.min_force) / max(1.0, (state.cue.max_force - state.cue.min_force))
        force_ratio = max(0.0, min(1.0, force_ratio))
        meter = pygame.Rect(rect.x + 22, rect.y + 37, rect.width - 88, 11)
        pygame.draw.rect(self.surface, (9, 14, 17), meter, border_radius=7)
        fill_rect = meter.copy()
        fill_rect.width = max(8, int(meter.width * force_ratio))
        fill_color = self._lerp_color((81, 221, 143), (245, 98, 76), force_ratio)
        pygame.draw.rect(self.surface, fill_color, fill_rect, border_radius=7)
        pygame.draw.rect(self.surface, (221, 233, 222), meter, width=1, border_radius=7)

        percent = self._render_text_cached(self.status_font, f"{int(force_ratio * 100):02d}%", (238, 246, 232))
        self.surface.blit(percent, percent.get_rect(midleft=(meter.right + 12, meter.centery - 1)))

    def _trimmed_text(
        self,
        text: str,
        font: pygame.font.Font,
        max_width: int,
        color: tuple[int, int, int],
    ) -> pygame.Surface:
        """Render text, trimming with an ellipsis if it is too wide."""
        if font.size(text)[0] <= max_width:
            return self._render_text_cached(font, text, color)

        trimmed = text
        while trimmed and font.size(trimmed + "...")[0] > max_width:
            trimmed = trimmed[:-1]
        return self._render_text_cached(font, (trimmed or text[:1]) + "...", color)

    def _player_display_numbers(self, state: GameState, player_index: int) -> list[int]:
        """Return the ball numbers shown in a player's remaining-ball row."""
        if player_index >= len(state.players):
            return []

        player = state.players[player_index]
        if player.group == "solid":
            numbers = list(range(1, 8))
        elif player.group == "stripe":
            numbers = list(range(9, 16))
        else:
            numbers = []

        if player.group in ("solid", "stripe") and all(self._ball_is_pocketed(state, number) for number in numbers):
            if not self._ball_is_pocketed(state, 8):
                numbers = [8]
        return numbers

    def _draw_remaining_ball_slots(
        self,
        state: GameState,
        numbers: list[int],
        rect: pygame.Rect,
        align_right: bool,
    ) -> None:
        """Draw remaining ball icons and dimmed sockets."""
        if not numbers:
            return

        icon_radius = 8
        gap = 5
        slot_count = max(7, len(numbers))
        row_width = slot_count * icon_radius * 2 + (slot_count - 1) * gap
        avatar_space = 66

        if align_right:
            x = rect.left + avatar_space
        else:
            x = rect.right - avatar_space - row_width
        y = rect.y + 37

        for index in range(slot_count):
            slot_rect = pygame.Rect(x + index * (icon_radius * 2 + gap), y, icon_radius * 2, icon_radius * 2)
            pygame.draw.circle(self.surface, (7, 10, 12), slot_rect.center, icon_radius)
            pygame.draw.circle(self.surface, (89, 102, 102), slot_rect.center, icon_radius, width=1)

        for index, number in enumerate(numbers[:slot_count]):
            if self._ball_is_pocketed(state, number):
                continue
            slot_rect = pygame.Rect(x + index * (icon_radius * 2 + gap), y, icon_radius * 2, icon_radius * 2)
            mini_ball = self._mini_ball_surface(number, icon_radius)
            self.surface.blit(
                mini_ball,
                mini_ball.get_rect(center=slot_rect.center),
            )

    def _mini_ball_surface(self, number: int, radius: int, dimmed: bool = False) -> pygame.Surface:
        """Return a cached small ball icon for the HUD."""
        key = (number, radius, dimmed)
        cached = self._mini_ball_cache.get(key)
        if cached is not None:
            return cached

        size = radius * 2 + 4
        center = (size // 2, size // 2)
        surface = pygame.Surface((size, size), pygame.SRCALPHA)
        color = self.number_colors.get(number, self.white)
        alpha = 120 if dimmed else 255

        if number == 0:
            pygame.draw.circle(surface, (*self.white, alpha), center, radius)
        elif 9 <= number <= 15:
            pygame.draw.circle(surface, (*self.white, alpha), center, radius)
            stripe_rect = pygame.Rect(center[0] - radius, center[1] - radius // 2, radius * 2, radius)
            pygame.draw.rect(surface, (*color, alpha), stripe_rect)
            mask = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.circle(mask, (255, 255, 255, 255), center, radius)
            surface.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        else:
            pygame.draw.circle(surface, (*color, alpha), center, radius)

        pygame.draw.circle(surface, (255, 255, 255, 230 if not dimmed else 110), center, max(3, radius // 2))
        label = self._render_text_cached(self.mini_ball_font, str(number), self.black)
        surface.blit(label, label.get_rect(center=center))
        pygame.draw.circle(surface, (6, 6, 6, alpha), center, radius, width=1)
        surface = surface.convert_alpha()
        self._mini_ball_cache[key] = surface
        return surface

    @staticmethod
    def _ball_is_pocketed(state: GameState, number: int) -> bool:
        """Return whether a numbered ball is currently pocketed."""
        for ball in state.balls:
            if ball.number == number:
                return ball.pocketed
        return True
