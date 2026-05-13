"""Project constants and static configuration values.

Keep global constants here so physics and rendering can share one source of truth.
"""

from __future__ import annotations

import pygame


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
FPS = 60

TABLE_MARGIN_X = 90
TABLE_MARGIN_Y = 70
RAIL_THICKNESS = 30

TABLE_OUTER_RECT = pygame.Rect(
    TABLE_MARGIN_X,
    TABLE_MARGIN_Y,
    WINDOW_WIDTH - TABLE_MARGIN_X * 2,
    WINDOW_HEIGHT - TABLE_MARGIN_Y * 2,
)

PLAY_RECT = pygame.Rect(
    TABLE_OUTER_RECT.left + RAIL_THICKNESS,
    TABLE_OUTER_RECT.top + RAIL_THICKNESS,
    TABLE_OUTER_RECT.width - RAIL_THICKNESS * 2,
    TABLE_OUTER_RECT.height - RAIL_THICKNESS * 2,
)

# Regulation-style proportions on the 2:1 play surface:
# 100 in x 50 in table, 2.25 in balls, roughly 4.5 in pocket mouths.
BALL_RADIUS = 12
POCKET_RADIUS = 24

MIN_FORCE = 240.0
MAX_FORCE = 10000.0
DEFAULT_FORCE = 680.0

PHYSICS_DT = 1.0 / 120.0
FRICTION_PER_STEP = 0.988
STOP_SPEED = 8.0
BALL_RESTITUTION = 0.98
CUSHION_RESTITUTION = 0.7

BACKGROUND_COLOR = (24, 39, 25)
PANEL_COLOR = (30, 62, 41)
BUTTON_COLOR = (43, 96, 62)
BUTTON_HOVER_COLOR = (58, 131, 82)
TEXT_COLOR = (235, 240, 230)
