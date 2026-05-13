"""Main gameplay runtime loop for the billiards project."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import random

import pygame

from billiards.config import (
    BALL_RADIUS,
    DEFAULT_FORCE,
    FPS,
    MAX_FORCE,
    MIN_FORCE,
    PHYSICS_DT,
    PLAY_RECT,
    POCKET_RADIUS,
    STOP_SPEED,
    TABLE_OUTER_RECT,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from billiards.bot import BotPlanner, ShotCandidate
from billiards.effects import VisualEffects
from billiards.input_controller import InputController
from billiards.modes import (
    LEGACY_CPU_MODE,
    PLAYER_VS_PLAYER_MODE,
    difficulty_for_mode,
    label_for_mode,
    normalize_game_mode,
)
from billiards.models import Ball, Pocket, Player, ShotPlan, Table
from billiards.physics import PhysicsEngine
from billiards.renderer import GameRenderer
from billiards.rules import RulesEngine, ShotEvaluation
from billiards.state import GameState
from billiards.turn_manager import TurnManager


def clamp(value: float, low: float, high: float) -> float:
    """Clamp number in [low, high]."""
    return max(low, min(high, value))


def _plan_cpu_shot_for_state(state: GameState, difficulty: str) -> tuple[ShotPlan | None, ShotCandidate | None]:
    """Plan a CPU shot on a copied state so the render thread can keep drawing."""
    planner = BotPlanner(difficulty)
    shot = planner.plan_shot(state)
    return shot, planner.last_selected_candidate


class BilliardsGameApp:
    """Runs the playable billiards gameplay loop."""

    def __init__(self, mode: str = LEGACY_CPU_MODE) -> None:
        """Initialize pygame systems and gameplay state."""
        self.mode = normalize_game_mode(mode)
        self.bot_difficulty = difficulty_for_mode(self.mode)
        self._rng = random.Random()

        pygame.init()
        pygame.display.set_caption("2D Billiards")
        try:
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), vsync=1)
        except (TypeError, pygame.error):
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        self.renderer = GameRenderer(self.screen)
        self.small_font = pygame.font.SysFont("consolas", 15)
        self.banner_small_font = pygame.font.SysFont("consolas", 22, bold=True)
        self.input_controller = InputController()
        self.bot_planner = BotPlanner(self.bot_difficulty)

        self.physics_engine = PhysicsEngine()
        self.rules_engine = RulesEngine()
        self.turn_manager = TurnManager(self.physics_engine, self.rules_engine)
        self.state = self._build_initial_state()
        self.undo_history: list[GameState] = []

        self.running = True
        self.next_action: str | None = None
        self.paused = False
        self.last_rule_message = "Ready."
        self.cpu_think_timer = self._cpu_think_delay()
        self.physics_accumulator = 0.0
        self.bot_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="billiards-bot")
        self.pending_cpu_shot: Future[tuple[ShotPlan | None, ShotCandidate | None]] | None = None
        self._aim_target_direction: pygame.Vector2 | None = None
        self.effects = VisualEffects()
        self._text_cache: dict[tuple[int, str, tuple[int, int, int]], pygame.Surface] = {}

    def _cpu_think_delay(self) -> float:
        """Return the visible CPU delay for the selected difficulty."""
        if self.bot_difficulty == "insane":
            return 0.18
        if self.bot_difficulty == "hard":
            return 0.35
        return 0.75

    def _build_initial_state(self) -> GameState:
        """Create table geometry, players, and initial balls."""
        pockets = [
            Pocket(position=pygame.Vector2(PLAY_RECT.left, PLAY_RECT.top), radius=POCKET_RADIUS),
            Pocket(position=pygame.Vector2(PLAY_RECT.centerx, PLAY_RECT.top), radius=POCKET_RADIUS),
            Pocket(position=pygame.Vector2(PLAY_RECT.right, PLAY_RECT.top), radius=POCKET_RADIUS),
            Pocket(position=pygame.Vector2(PLAY_RECT.left, PLAY_RECT.bottom), radius=POCKET_RADIUS),
            Pocket(position=pygame.Vector2(PLAY_RECT.centerx, PLAY_RECT.bottom), radius=POCKET_RADIUS),
            Pocket(position=pygame.Vector2(PLAY_RECT.right, PLAY_RECT.bottom), radius=POCKET_RADIUS),
        ]

        table = Table(
            play_rect=PLAY_RECT.copy(),
            outer_rect=TABLE_OUTER_RECT.copy(),
            pockets=pockets,
        )

        if self.mode == PLAYER_VS_PLAYER_MODE:
            players = [
                Player(name="Player 1", is_cpu=False),
                Player(name="Player 2", is_cpu=False),
            ]
        else:
            players = [
                Player(name="Player 1", is_cpu=False),
                Player(name=f"CPU ({self.bot_difficulty.title()})", is_cpu=True),
            ]

        state = GameState(
            mode=label_for_mode(self.mode),
            table=table,
            players=players,
            current_player_index=self._opening_player_index(),
        )

        state.balls = self._build_ball_layout()
        state.cue.force = DEFAULT_FORCE
        state.cue.min_force = MIN_FORCE
        state.cue.max_force = MAX_FORCE
        return state

    def _build_ball_layout(self) -> list[Ball]:
        """Place cue ball and a full 15-ball rack."""
        balls: list[Ball] = []

        cue_pos = pygame.Vector2(PLAY_RECT.left + PLAY_RECT.width * 0.23, PLAY_RECT.centery)
        balls.append(Ball(number=0, position=cue_pos, radius=BALL_RADIUS))

        rack_origin = pygame.Vector2(PLAY_RECT.left + PLAY_RECT.width * 0.70, PLAY_RECT.centery)
        object_numbers = [number for number in range(1, 16) if number != 8]
        self._rng.shuffle(object_numbers)
        next_number = iter(object_numbers)
        rack_numbers = [
            [next(next_number)],
            [next(next_number), next(next_number)],
            [next(next_number), 8, next(next_number)],
            [next(next_number), next(next_number), next(next_number), next(next_number)],
            [next(next_number), next(next_number), next(next_number), next(next_number), next(next_number)],
        ]
        row_spacing = BALL_RADIUS * 1.735

        for row_index, row_numbers in enumerate(rack_numbers):
            x = rack_origin.x + row_index * row_spacing
            y_start = rack_origin.y - row_index * BALL_RADIUS
            for item_index, number in enumerate(row_numbers):
                y = y_start + item_index * BALL_RADIUS * 2
                balls.append(Ball(number=number, position=pygame.Vector2(x, y), radius=BALL_RADIUS))

        return balls

    def _opening_player_index(self) -> int:
        """Randomly choose the breaker in CPU matches."""
        if self.mode == PLAYER_VS_PLAYER_MODE:
            return 0
        return self._rng.randrange(2)

    def _reset_match(self, message: str = "Ready.") -> None:
        """Reset match-owned state without rebuilding the pygame window."""
        self._cancel_cpu_plan()
        self._aim_target_direction = None
        self.effects.clear()
        self.state = self._build_initial_state()
        self.undo_history.clear()
        self.turn_manager = TurnManager(self.physics_engine, self.rules_engine)
        self.bot_planner = BotPlanner(self.bot_difficulty)
        self.physics_accumulator = 0.0
        self.last_rule_message = message
        self.cpu_think_timer = self._cpu_think_delay()

    def run(self) -> str | None:
        """Main gameplay loop."""
        try:
            while self.running:
                dt = self.clock.tick(FPS) / 1000.0
                self._handle_events()
                self._update(dt)
                self._draw()
                pygame.display.flip()
        finally:
            self._cancel_cpu_plan()
            self.bot_executor.shutdown(wait=False, cancel_futures=True)
            pygame.quit()
        return self.next_action

    def _handle_events(self) -> None:
        """Handle keyboard and mouse control through InputController intents."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.KEYDOWN and self._handle_keydown(event.key):
                continue

            if self.paused:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_pause_menu_click(event.pos)
                continue

            intent = self.input_controller.handle_gameplay_event(event)
            player_controls_enabled = self._player_controls_enabled()

            if player_controls_enabled and abs(intent.force_delta) > 1e-8:
                self.state.cue.force = clamp(
                    self.state.cue.force + intent.force_delta,
                    self.state.cue.min_force,
                    self.state.cue.max_force,
                )

            if player_controls_enabled and event.type == pygame.MOUSEMOTION:
                self._update_hover_aim(event.pos)

            if player_controls_enabled and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._update_hover_aim(event.pos, immediate=True)
                self._shoot_from_current_cue()

            if player_controls_enabled and event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                if self.state.ball_in_hand:
                    self._try_place_cue_ball(event.pos)

            if player_controls_enabled and intent.request_shot:
                self._shoot_from_current_cue()

    def _handle_keydown(self, key: int) -> bool:
        """Handle global gameplay hotkeys. Return True when consumed."""
        if key == pygame.K_ESCAPE:
            self.paused = not self.paused
            return True

        if self.paused:
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.paused = False
            return True

        if key == pygame.K_r:
            self._reset_match("State reset.")
            return True

        if key == pygame.K_u:
            self._cancel_cpu_plan()
            self._undo_last_shot()
            return True

        return False

    def _player_controls_enabled(self) -> bool:
        """Return whether the current frame accepts human shot controls."""
        return not self.state.current_player().is_cpu and self.state.winner_index is None

    def _update_hover_aim(self, mouse_pos: tuple[int, int], immediate: bool = False) -> None:
        """Update aim direction from mouse position."""
        if self.state.turn.shot_in_progress:
            return

        cue_ball = self.state.cue_ball()
        if cue_ball is None:
            return

        direction = self.input_controller.aim_from_mouse(cue_ball.position, mouse_pos)
        if direction is not None:
            self._aim_target_direction = direction
            if immediate or self.state.cue.aim_direction.length_squared() <= 1e-8:
                self.state.cue.aim_direction = direction

    def _smooth_hover_aim(self, dt: float) -> None:
        """Ease the cue guide toward the latest mouse direction."""
        target = self._aim_target_direction
        if target is None or self.state.turn.shot_in_progress:
            return

        current = self.state.cue.aim_direction
        if current.length_squared() <= 1e-8:
            self.state.cue.aim_direction = target
            return

        blend = max(0.0, min(1.0, dt * 24.0))
        smoothed = current.lerp(target, blend)
        if smoothed.length_squared() > 1e-8:
            self.state.cue.aim_direction = smoothed.normalize()

    def _shoot_from_current_cue(self) -> None:
        """Request shot using current cue direction and force."""
        if self.state.ball_in_hand and not self._cue_ball_position_is_valid():
            self.last_rule_message = "Place the cue ball in a clear spot."
            return
        self._start_shot(self.state.cue.aim_direction, self.state.cue.force)

    def _start_shot(self, direction: pygame.Vector2, force: float) -> None:
        """Try to start a shot and update status text when accepted."""
        if direction.length_squared() <= 1e-8:
            return

        before_start = self.state.turn.shot_in_progress
        shooting_player_is_cpu = self.state.current_player().is_cpu
        snapshot = None if shooting_player_is_cpu else deepcopy(self.state)
        self.turn_manager.start_shot(self.state, ShotPlan(direction=direction.normalize(), force=force))
        if self.state.turn.shot_in_progress and not before_start:
            self.physics_accumulator = 0.0
            cue_ball = self.state.cue_ball()
            if cue_ball is not None:
                self.effects.spawn_shot(cue_ball.position)
            if snapshot is not None:
                self.undo_history.append(snapshot)
            self.last_rule_message = ""

    def _try_place_cue_ball(self, mouse_pos: tuple[int, int]) -> None:
        """Place the cue ball during ball-in-hand if the spot is legal."""
        position = pygame.Vector2(mouse_pos)
        if not self._cue_ball_position_is_valid(position):
            self.last_rule_message = "Cannot place cue ball there."
            return

        self._place_cue_ball(position)
        self.last_rule_message = "Cue ball placed. Move mouse to aim."

    def _place_cue_ball(self, position: pygame.Vector2) -> None:
        """Move the cue ball to a legal ball-in-hand position."""
        cue_ball = self.state.cue_ball()
        if cue_ball is None:
            return

        cue_ball.position = position.copy()
        cue_ball.velocity.update(0.0, 0.0)
        cue_ball.pocketed = False

    def _cue_ball_position_is_valid(self, position: pygame.Vector2 | None = None) -> bool:
        """Return whether the cue ball can legally sit at position."""
        if self.state.table is None:
            return False

        cue_ball = self.state.ball_by_number(0)
        if cue_ball is None:
            return False

        candidate = position.copy() if position is not None else cue_ball.position
        rect = self.state.table.play_rect
        radius = cue_ball.radius
        if not (
            rect.left + radius <= candidate.x <= rect.right - radius
            and rect.top + radius <= candidate.y <= rect.bottom - radius
        ):
            return False

        for pocket in self.state.table.pockets:
            if (pocket.position - candidate).length_squared() < (pocket.radius + radius * 0.55) ** 2:
                return False

        for ball in self.state.active_balls():
            if ball.number == 0:
                continue
            clearance = ball.radius + radius + 2.0
            if (ball.position - candidate).length_squared() < clearance * clearance:
                return False

        return True

    def _undo_last_shot(self) -> None:
        """Restore the table to the state before the latest human shot."""
        if self.state.turn.shot_in_progress or not self.state.all_balls_stopped(STOP_SPEED):
            self.last_rule_message = "Cannot undo while balls are moving."
            return
        if not self.undo_history:
            self.last_rule_message = "No shot to undo."
            return

        self.state = self.undo_history.pop()
        self.turn_manager = TurnManager(self.physics_engine, self.rules_engine)
        self.physics_accumulator = 0.0
        self._aim_target_direction = None
        self.effects.clear()
        self.cpu_think_timer = self._cpu_think_delay()
        self.last_rule_message = "Undid last shot."

    def _cancel_cpu_plan(self) -> None:
        """Forget any in-flight CPU plan; the worker only owns a copied state."""
        if self.pending_cpu_shot is None:
            return
        self.pending_cpu_shot.cancel()
        self.pending_cpu_shot = None

    def _update(self, dt: float) -> None:
        """Advance one frame of gameplay state."""
        if self.paused:
            return
        if self.state.table is None:
            return

        frame_dt = max(0.0, min(dt, 0.05))
        self._update_aim_from_mouse(frame_dt)
        self.effects.update(frame_dt)
        if self.state.turn.shot_in_progress:
            evaluation = self._advance_active_shot(frame_dt)
            if evaluation is not None:
                self.last_rule_message = self._shot_result_message(evaluation)
                self.cpu_think_timer = self._cpu_think_delay()
        else:
            if self.state.all_balls_stopped(STOP_SPEED):
                self.physics_accumulator = 0.0
            else:
                self._advance_free_motion(frame_dt)
            self._maybe_start_cpu_shot(frame_dt)

    def _update_aim_from_mouse(self, dt: float) -> None:
        """Refresh and smooth human aim while the table is waiting for a shot."""
        if self.state.winner_index is not None:
            return
        if self.state.turn.shot_in_progress:
            return
        if self.state.current_player().is_cpu:
            return
        if not self.state.all_balls_stopped(STOP_SPEED):
            return

        self._update_hover_aim(pygame.mouse.get_pos())
        self._smooth_hover_aim(dt)

    def _advance_active_shot(self, dt: float):
        """Advance shot physics at a fixed rate for steadier motion."""
        self.physics_accumulator = min(self.physics_accumulator + dt, PHYSICS_DT * 8)
        evaluation = None
        while self.physics_accumulator >= PHYSICS_DT:
            event_count = len(self.state.turn.events)
            evaluation = self.turn_manager.update_active_shot(self.state, PHYSICS_DT)
            events = self.state.turn.events[event_count:]
            self.effects.spawn_for_events(
                self.state,
                events,
                self.renderer.number_colors,
            )
            self.physics_accumulator -= PHYSICS_DT
            if evaluation is not None:
                self.physics_accumulator = 0.0
                break
        return evaluation

    def _advance_free_motion(self, dt: float) -> None:
        """Advance non-shot settling physics at the same fixed timestep."""
        self.physics_accumulator = min(self.physics_accumulator + dt, PHYSICS_DT * 8)
        while self.physics_accumulator >= PHYSICS_DT:
            self.physics_engine.step(self.state, PHYSICS_DT)
            self.physics_accumulator -= PHYSICS_DT
            if self.state.all_balls_stopped(STOP_SPEED):
                self.physics_accumulator = 0.0
                break

    def _maybe_start_cpu_shot(self, dt: float) -> None:
        """Let the CPU player choose and start a shot when it owns the turn."""
        if self.state.winner_index is not None:
            self._cancel_cpu_plan()
            return
        if self.state.turn.shot_in_progress:
            return
        if not self.state.current_player().is_cpu:
            self._cancel_cpu_plan()
            self.cpu_think_timer = self._cpu_think_delay()
            return
        if not self.state.all_balls_stopped(STOP_SPEED):
            return

        if self.state.ball_in_hand:
            self._place_cpu_ball_in_hand()

        if self.pending_cpu_shot is not None:
            if not self.pending_cpu_shot.done():
                self.last_rule_message = "CPU is planning..."
                return

            try:
                shot, candidate = self.pending_cpu_shot.result()
            except Exception as exc:
                shot = None
                candidate = None
                self.last_rule_message = f"CPU plan failed: {exc}"
            self.pending_cpu_shot = None

            if shot is None:
                if not self.last_rule_message.startswith("CPU plan failed"):
                    self.last_rule_message = "CPU has no legal shot."
                self.cpu_think_timer = self._cpu_think_delay()
                return

            self.bot_planner.last_selected_candidate = candidate
            self.last_rule_message = "CPU shoots."
            self._start_shot(shot.direction, shot.force)
            return

        self.cpu_think_timer -= dt
        if self.cpu_think_timer > 0.0:
            self.last_rule_message = "CPU is planning..."
            return

        self.last_rule_message = "CPU is planning..."
        self.pending_cpu_shot = self.bot_executor.submit(
            _plan_cpu_shot_for_state,
            deepcopy(self.state),
            self.bot_difficulty,
        )

    def _place_cpu_ball_in_hand(self) -> None:
        """Let the CPU consume ball-in-hand with a smart placement."""
        position = self.bot_planner.choose_ball_in_hand_position(self.state)
        if position is not None and self._cue_ball_position_is_valid(position):
            self._place_cue_ball(position)
            self.last_rule_message = "CPU places cue ball."
        else:
            self.last_rule_message = "CPU keeps cue ball on the spot."
        self.state.ball_in_hand = False
        self._aim_target_direction = None

    def _shot_result_message(self, evaluation: ShotEvaluation) -> str:
        """Return a short result message for the completed shot."""
        if evaluation.winner_index is not None and 0 <= evaluation.winner_index < len(self.state.players):
            return f"{self.state.players[evaluation.winner_index].name} wins."

        pocketed_numbers = [
            number
            for number in self.state.turn.pocketed_numbers
            if number != 0
        ]
        pocketed = f"Pocketed: {', '.join(str(number) for number in pocketed_numbers)}"

        if evaluation.foul:
            if pocketed_numbers:
                return f"Foul. Ball in hand. {pocketed}"
            return "Foul. Ball in hand."

        if pocketed_numbers:
            return pocketed
        return "No ball pocketed."

    def _draw(self) -> None:
        """Draw table, balls, cue, and gameplay HUD overlay."""
        self.renderer.draw_table(self.state)
        self.renderer.draw_balls(self.state)
        self.effects.draw(self.screen)

        if self.state.all_balls_stopped(STOP_SPEED):
            if not self.state.current_player().is_cpu and self.state.winner_index is None:
                self.renderer.draw_shot_preview(self.state)
            self.renderer.draw_cue(self.state)
            if self.state.ball_in_hand:
                mouse_pos = pygame.mouse.get_pos()
                self.renderer.draw_ball_in_hand_preview(
                    self.state,
                    mouse_pos,
                    self._cue_ball_position_is_valid(pygame.Vector2(mouse_pos)),
                )

        self.renderer.draw_hud(self.state, self.last_rule_message)
        if self.state.winner_index is not None:
            self.renderer.draw_winner_banner(self.state)
        if self.paused:
            self._draw_pause_menu()

    def _render_text_cached(
        self,
        font: pygame.font.Font,
        text: str,
        color: tuple[int, int, int],
    ) -> pygame.Surface:
        """Render text once and reuse it while unchanged."""
        key = (id(font), text, color)
        cached = self._text_cache.get(key)
        if cached is None:
            cached = font.render(text, True, color).convert_alpha()
            self._text_cache[key] = cached
        return cached

    def _pause_menu_rect(self) -> pygame.Rect:
        """Return the centered pause dialog panel bounds."""
        rect = pygame.Rect(0, 0, 500, 386)
        rect.center = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        return rect

    def _pause_menu_options(self) -> list[tuple[str, str, pygame.Rect]]:
        """Return pause-menu button labels, actions, and rects."""
        panel_rect = self._pause_menu_rect()
        width = 360
        height = 54
        gap = 14
        x = panel_rect.centerx - width // 2
        first_y = panel_rect.y + 132
        return [
            ("Resume", "resume", pygame.Rect(x, first_y, width, height)),
            ("Back to Menu", "menu", pygame.Rect(x, first_y + height + gap, width, height)),
            ("Quit Game", "quit", pygame.Rect(x, first_y + (height + gap) * 2, width, height)),
        ]

    def _handle_pause_menu_click(self, position: tuple[int, int]) -> None:
        """Run the selected pause-menu action."""
        for _, action, rect in self._pause_menu_options():
            if not rect.collidepoint(position):
                continue
            if action == "resume":
                self.paused = False
            elif action == "menu":
                self.next_action = "menu"
                self.running = False
            elif action == "quit":
                self.next_action = None
                self.running = False
            return

    def _draw_pause_menu(self) -> None:
        """Draw the ESC pause menu."""
        dim = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 138))
        self.screen.blit(dim, (0, 0))

        rect = self._pause_menu_rect()
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, (8, 14, 17, 232), panel.get_rect(), border_radius=18)
        pygame.draw.rect(panel, (230, 242, 226, 116), panel.get_rect(), width=1, border_radius=18)
        pygame.draw.line(panel, (90, 220, 140, 176), (46, 82), (rect.width - 46, 82), width=2)
        self.screen.blit(panel, rect.topleft)

        title = self._render_text_cached(self.banner_small_font, "Paused", (238, 246, 232))
        self.screen.blit(title, title.get_rect(center=(rect.centerx, rect.y + 46)))

        mouse_pos = pygame.mouse.get_pos()
        for label, _, button_rect in self._pause_menu_options():
            hovered = button_rect.collidepoint(mouse_pos)
            fill = (43, 113, 78) if hovered else (18, 29, 32)
            outline = (242, 225, 164) if hovered else (118, 156, 138)
            pygame.draw.rect(self.screen, fill, button_rect, border_radius=10)
            pygame.draw.rect(self.screen, outline, button_rect, width=2, border_radius=10)
            text = self._render_text_cached(self.banner_small_font, label, (238, 246, 232))
            self.screen.blit(text, text.get_rect(center=button_rect.center))

        hint = self._render_text_cached(self.small_font, "ESC or Enter resumes", (196, 214, 202))
        self.screen.blit(hint, hint.get_rect(center=(rect.centerx, rect.bottom - 30)))

def run_gameplay(mode: str = LEGACY_CPU_MODE) -> str | None:
    """Run playable gameplay mode directly."""
    mode = normalize_game_mode(mode)
    app = BilliardsGameApp(mode=mode)
    return app.run()


if __name__ == "__main__":
    run_gameplay()
