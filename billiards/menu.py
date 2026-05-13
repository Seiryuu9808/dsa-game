"""Start menu for choosing a billiards game mode."""

from __future__ import annotations

from dataclasses import dataclass
import os

import pygame

from billiards.config import BACKGROUND_COLOR, FPS, TEXT_COLOR, WINDOW_HEIGHT, WINDOW_WIDTH
from billiards.modes import (
    CPU_MODE_EASY,
    CPU_MODE_HARD,
    CPU_MODE_INSANE,
    CPU_MODE_MEDIUM,
    PLAYER_VS_PLAYER_MODE,
)


@dataclass(frozen=True)
class MenuOption:
    """Clickable game mode option."""

    label: str
    mode: str
    shortcut: int
    rect: pygame.Rect


@dataclass(frozen=True)
class MenuOptionSpec:
    """Mode metadata before layout is applied."""

    label: str
    mode: str
    shortcut: int
    row: int
    column: int
    span: int = 1


class MainMenu:
    """Simple pygame menu for selecting the match type."""

    OPTION_CARD_WIDTH = 390
    OPTION_CARD_HEIGHT = 74
    OPTION_GAP = 16
    OPTION_START_Y = 324
    OPTION_SPECS = (
        MenuOptionSpec(
            "Bot: Easy",
            CPU_MODE_EASY,
            pygame.K_1,
            0,
            0,
        ),
        MenuOptionSpec(
            "Bot: Medium",
            CPU_MODE_MEDIUM,
            pygame.K_2,
            0,
            1,
        ),
        MenuOptionSpec(
            "Bot: Hard",
            CPU_MODE_HARD,
            pygame.K_3,
            1,
            0,
        ),
        MenuOptionSpec(
            "Bot: Insane",
            CPU_MODE_INSANE,
            pygame.K_4,
            1,
            1,
        ),
        MenuOptionSpec(
            "Player vs Player",
            PLAYER_VS_PLAYER_MODE,
            pygame.K_5,
            2,
            0,
            span=2,
        ),
    )

    def __init__(self) -> None:
        """Create menu window resources."""
        pygame.init()
        pygame.display.set_caption("2D Billiards - Menu")
        try:
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), vsync=1)
        except (TypeError, pygame.error):
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()
        self.title_font = self._load_font("Bungee-Regular.ttf", 54, "segoeui", True)
        self.option_font = self._load_font("Bangers-Regular.ttf", 32, "segoeui", True)
        self.helper_font = pygame.font.SysFont("consolas", 18)
        self.small_font = pygame.font.SysFont("consolas", 16)
        self.options = self._build_options()
        self._background_cache: pygame.Surface | None = None
        self._table_preview_cache: pygame.Surface | None = None
        self._text_cache: dict[tuple[int, str, tuple[int, int, int]], pygame.Surface] = {}

    def _load_font(self, file_name: str, size: int, fallback_name: str, fallback_bold: bool = False) -> pygame.font.Font:
        """Load bundled menu font with a safe system fallback."""
        project_root = os.path.dirname(os.path.dirname(__file__))
        font_path = os.path.join(project_root, "assets", "fonts", file_name)
        if os.path.exists(font_path):
            return pygame.font.Font(font_path, size)
        return pygame.font.SysFont(fallback_name, size, bold=fallback_bold)

    def _build_options(self) -> list[MenuOption]:
        """Return positioned menu buttons."""
        card_width = self.OPTION_CARD_WIDTH
        height = self.OPTION_CARD_HEIGHT
        gap = self.OPTION_GAP
        wide_width = card_width * 2 + gap
        left_x = (WINDOW_WIDTH - wide_width) // 2
        options: list[MenuOption] = []
        for spec in self.OPTION_SPECS:
            x = left_x + spec.column * (card_width + gap)
            y = self.OPTION_START_Y + spec.row * (height + gap)
            width = card_width * spec.span + gap * (spec.span - 1)
            options.append(
                MenuOption(
                    label=spec.label,
                    mode=spec.mode,
                    shortcut=spec.shortcut,
                    rect=pygame.Rect(x, y, width, height),
                )
            )
        return options

    def mode_for_key(self, key: int) -> str | None:
        """Return selected mode for a keyboard key, if any."""
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_b):
            return CPU_MODE_MEDIUM
        if key == pygame.K_p:
            return PLAYER_VS_PLAYER_MODE

        for option in self.options:
            if key == option.shortcut:
                return option.mode
        return None

    def mode_at_pos(self, position: tuple[int, int]) -> str | None:
        """Return selected mode for a mouse position, if any."""
        for option in self.options:
            if option.rect.collidepoint(position):
                return option.mode
        return None

    def run(self) -> str | None:
        """Run the menu loop and return the selected gameplay mode."""
        while True:
            mouse_pos = pygame.mouse.get_pos()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return None

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        return None

                    mode = self.mode_for_key(event.key)
                    if mode is not None:
                        return mode

                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mode = self.mode_at_pos(event.pos)
                    if mode is not None:
                        return mode

            self._draw(mouse_pos)
            pygame.display.flip()
            self.clock.tick(FPS)

    def _draw(self, mouse_pos: tuple[int, int]) -> None:
        """Draw the menu screen."""
        self._draw_background()
        self._draw_table_preview()

        title = self._render_text_cached(self.title_font, "2D Billiards", TEXT_COLOR)
        shadow = self._render_text_cached(self.title_font, "2D Billiards", (5, 8, 9))
        self.screen.blit(shadow, shadow.get_rect(center=(WINDOW_WIDTH // 2 + 3, 126)))
        self.screen.blit(title, title.get_rect(center=(WINDOW_WIDTH // 2, 122)))

        subtitle = self._render_text_cached(self.helper_font, "Pick a table and sink the 8 to finish the rack", (216, 232, 219))
        self.screen.blit(subtitle, subtitle.get_rect(center=(WINDOW_WIDTH // 2, 194)))

        for option in self.options:
            self._draw_option(option, option.rect.collidepoint(mouse_pos))

        footer = self._render_text_cached(self.small_font, "1-5 select   Enter medium   P player match   ESC quit", (194, 207, 196))
        self.screen.blit(footer, footer.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT - 34)))

    def _render_text_cached(
        self,
        font: pygame.font.Font,
        text: str,
        color: tuple[int, int, int],
    ) -> pygame.Surface:
        """Render static menu text once."""
        key = (id(font), text, color)
        cached = self._text_cache.get(key)
        if cached is None:
            cached = font.render(text, True, color).convert_alpha()
            self._text_cache[key] = cached
        return cached

    def _lerp_color(self, start: tuple[int, int, int], end: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
        """Blend two RGB colors."""
        amount = max(0.0, min(1.0, amount))
        return (
            int(start[0] + (end[0] - start[0]) * amount),
            int(start[1] + (end[1] - start[1]) * amount),
            int(start[2] + (end[2] - start[2]) * amount),
        )

    def _draw_background(self) -> None:
        """Draw the menu room backdrop."""
        if self._background_cache is not None:
            self.screen.blit(self._background_cache, (0, 0))
            return

        cache = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT)).convert()
        top = (19, 31, 33)
        bottom = BACKGROUND_COLOR
        for y in range(WINDOW_HEIGHT):
            color = self._lerp_color(top, bottom, y / max(1, WINDOW_HEIGHT - 1))
            pygame.draw.line(cache, color, (0, y), (WINDOW_WIDTH, y))

        glow = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        pygame.draw.ellipse(glow, (45, 139, 98, 44), pygame.Rect(240, 54, 800, 360))
        pygame.draw.ellipse(glow, (0, 0, 0, 86), pygame.Rect(-130, -90, WINDOW_WIDTH + 260, WINDOW_HEIGHT + 180), width=92)
        cache.blit(glow, (0, 0))
        self._background_cache = cache
        self.screen.blit(cache, (0, 0))

    def _draw_table_preview(self) -> None:
        """Draw a small decorative table behind the menu title."""
        if self._table_preview_cache is not None:
            self.screen.blit(self._table_preview_cache, (0, 0))
            return

        cache = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        rect = pygame.Rect((WINDOW_WIDTH - 660) // 2, 224, 660, 70)
        shadow = rect.inflate(28, 20).move(0, 8)
        pygame.draw.rect(cache, (0, 0, 0, 78), shadow, border_radius=24)

        pygame.draw.rect(cache, (112, 64, 30), rect, border_radius=20)
        play = rect.inflate(-42, -26)
        pygame.draw.rect(cache, (15, 116, 78), play, border_radius=12)
        pygame.draw.rect(cache, (53, 177, 124), play.inflate(-8, -8), width=1, border_radius=8)
        for x in (play.left, play.centerx, play.right):
            for y in (play.top, play.bottom):
                pygame.draw.circle(cache, (6, 7, 7), (x, y), 17)
        for index, color in enumerate(((241, 213, 70), (44, 44, 44), (199, 55, 47), (58, 100, 194))):
            pygame.draw.circle(cache, color, (play.centerx - 42 + index * 28, play.centery), 10)
            pygame.draw.circle(cache, (255, 255, 255), (play.centerx - 45 + index * 28, play.centery - 4), 3)
        self._table_preview_cache = cache.convert_alpha()
        self.screen.blit(self._table_preview_cache, (0, 0))

    def _draw_option(self, option: MenuOption, hovered: bool) -> None:
        """Draw one menu option card."""
        rect = option.rect
        shadow = pygame.Surface((rect.width + 20, rect.height + 20), pygame.SRCALPHA)
        pygame.draw.rect(shadow, (0, 0, 0, 78), pygame.Rect(10, 12, rect.width, rect.height), border_radius=14)
        self.screen.blit(shadow, (rect.x - 10, rect.y - 10))

        fill = (43, 113, 78) if hovered else (20, 43, 42)
        outline = (242, 225, 164) if hovered else (111, 159, 137)
        pygame.draw.rect(self.screen, fill, rect, border_radius=12)
        pygame.draw.rect(self.screen, (255, 255, 255, 24), rect.inflate(-10, -10), width=1, border_radius=9)
        pygame.draw.rect(self.screen, outline, rect, width=2, border_radius=12)

        badge = pygame.Rect(rect.x + 22, rect.y + (rect.height - 48) // 2, 48, 48)
        pygame.draw.circle(self.screen, (11, 15, 17), badge.center, 25)
        pygame.draw.circle(self.screen, outline, badge.center, 23, width=2)
        number = {
            pygame.K_1: "1",
            pygame.K_2: "2",
            pygame.K_3: "3",
            pygame.K_4: "4",
            pygame.K_5: "5",
        }.get(option.shortcut, "")
        number_text = self._render_text_cached(self.option_font, number, TEXT_COLOR)
        self.screen.blit(number_text, number_text.get_rect(center=(badge.centerx, badge.centery - 1)))

        label = self._render_text_cached(self.option_font, option.label, TEXT_COLOR)
        self.screen.blit(label, label.get_rect(midleft=(rect.x + 94, rect.centery)))


def choose_game_mode() -> str | None:
    """Open the main menu and return a selected game mode."""
    return MainMenu().run()
