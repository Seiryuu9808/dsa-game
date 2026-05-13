"""CPU shot planner for player-vs-bot billiards."""

from __future__ import annotations

import math
import random
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import product

import pygame

from billiards.config import DEFAULT_FORCE, MAX_FORCE, MIN_FORCE, PHYSICS_DT
from billiards.models import Ball, PhysicsEvent, Pocket, ShotPlan
from billiards.physics import PhysicsEngine
from billiards.rules import RulesEngine, ShotEvaluation
from billiards.state import GameState
from billiards.turn_manager import TurnManager


@dataclass(frozen=True)
class BotDifficultyProfile:
    """Configuration knobs that make each CPU difficulty play differently."""

    name: str
    max_bank_rails: int
    max_kick_rails: int
    brute_force_step: int
    route_alignment_min: float
    min_cut_quality: float
    aim_error_degrees: float
    force_error_fraction: float
    top_choice_count: int
    direct_attempt_probability: float
    use_geometric_rails: bool
    use_bruteforce_rails: bool
    use_simulation: bool
    simulation_candidates: int = 0
    refine_angles: tuple[float, ...] = (0.0,)
    refine_force_scales: tuple[float, ...] = (1.0,)


BOT_DIFFICULTY_PROFILES = {
    "easy": BotDifficultyProfile(
        name="easy",
        max_bank_rails=0,
        max_kick_rails=0,
        brute_force_step=0,
        route_alignment_min=0.98,
        min_cut_quality=0.34,
        aim_error_degrees=10.5,
        force_error_fraction=0.26,
        top_choice_count=5,
        direct_attempt_probability=0.56,
        use_geometric_rails=False,
        use_bruteforce_rails=False,
        use_simulation=False,
    ),
    "medium": BotDifficultyProfile(
        name="medium",
        max_bank_rails=1,
        max_kick_rails=1,
        brute_force_step=0,
        route_alignment_min=0.972,
        min_cut_quality=0.23,
        aim_error_degrees=3.1,
        force_error_fraction=0.075,
        top_choice_count=2,
        direct_attempt_probability=1.0,
        use_geometric_rails=True,
        use_bruteforce_rails=False,
        use_simulation=False,
    ),
    "hard": BotDifficultyProfile(
        name="hard",
        max_bank_rails=2,
        max_kick_rails=2,
        brute_force_step=0,
        route_alignment_min=0.962,
        min_cut_quality=0.18,
        aim_error_degrees=1.15,
        force_error_fraction=0.035,
        top_choice_count=2,
        direct_attempt_probability=1.0,
        use_geometric_rails=True,
        use_bruteforce_rails=False,
        use_simulation=True,
        simulation_candidates=4,
    ),
    "insane": BotDifficultyProfile(
        name="insane",
        max_bank_rails=3,
        max_kick_rails=3,
        brute_force_step=3,
        route_alignment_min=0.948,
        min_cut_quality=0.12,
        aim_error_degrees=0.0,
        force_error_fraction=0.0,
        top_choice_count=1,
        direct_attempt_probability=1.0,
        use_geometric_rails=True,
        use_bruteforce_rails=True,
        use_simulation=True,
        simulation_candidates=8,
        refine_angles=(-0.25, 0.0, 0.25),
        refine_force_scales=(0.96, 1.0, 1.06),
    ),
}


@dataclass(frozen=True)
class ShotRoute:
    """A geometric route followed by the cue ball or object ball."""

    first_direction: pygame.Vector2
    points: tuple[pygame.Vector2, ...]
    distance: float
    rails: tuple[str, ...]


@dataclass(frozen=True)
class ShotCandidate:
    """One ranked bot shot option."""

    shot: ShotPlan
    target_number: int
    pocket_position: pygame.Vector2 | None
    score: float
    shot_type: str
    rail_sequence: tuple[str, ...]


@dataclass(frozen=True)
class CueRayHit:
    """Result of brute-force cue ray tracing until first ball contact."""

    target: Ball
    hit_position: pygame.Vector2
    object_direction: pygame.Vector2
    cue_points: tuple[pygame.Vector2, ...]
    cue_distance: float
    cue_rails: tuple[str, ...]


@dataclass(frozen=True)
class SimulatedShotResult:
    """Simulation rollout summary for one candidate shot."""

    candidate: ShotCandidate
    score: float
    legal_pocketed_count: int
    pocketed_target: bool
    foul: bool


class BotPlanner:
    """Chooses CPU shots with behavior tuned by difficulty."""

    # The simplified collision solver resolves balls after slight overlap, so a
    # mathematical 2-radius ghost ball overcuts many shots in this physics model.
    GHOST_BALL_FACTOR = 1.80
    HARD_DIRECT_GHOST_FACTORS = (1.42, 1.70, 1.98)
    INSANE_DIRECT_GHOST_FACTORS = (1.28, 1.42, 1.56, 1.70, 1.84, 1.98, 2.12)
    PATH_CLEARANCE_FACTOR = 1.18
    BOT_MAX_FORCE = 5400.0
    BRUTE_FORCE_DEGREES = 360
    # Bot rollouts must use the same timestep as live gameplay; otherwise
    # tight bank/kick shots can look pocketed to the bot but bounce out in play.
    SIMULATION_DT = PHYSICS_DT
    SIMULATION_STEPS = 840
    RAILS = ("left", "right", "top", "bottom")

    def __init__(self, difficulty: str = "medium") -> None:
        """Create a planner and store the latest selected candidate for HUD text."""
        self.last_selected_candidate: ShotCandidate | None = None
        self.profile = BOT_DIFFICULTY_PROFILES.get(difficulty, BOT_DIFFICULTY_PROFILES["medium"])
        self._rng = random.Random()
        self._rail_sequence_cache: dict[int, tuple[tuple[str, ...], ...]] = {}

    def plan_shot(self, state: GameState) -> ShotPlan | None:
        """Return the best available shot for the current bot player."""
        self.last_selected_candidate = None
        cue_ball = state.cue_ball()
        if cue_ball is None or state.table is None:
            return None

        if state.is_break_shot:
            return self._add_shot_error(
                self._plan_break_shot(state, cue_ball),
                aim_scale=0.55,
                force_scale=0.55,
            )

        legal_targets = self._legal_targets(state)
        if not legal_targets:
            return None

        if self.profile.name == "easy":
            return self._plan_easy_shot(state, cue_ball, legal_targets)

        candidates = self._build_ranked_candidates(state, cue_ball, legal_targets)
        if candidates:
            if self.profile.use_simulation:
                selected = self._select_simulated_candidate(state, candidates)
            else:
                selected = self._select_from_top(candidates)

            selected = self._add_candidate_error(selected)
            self.last_selected_candidate = selected
            return selected.shot

        fallback = self._fallback_contact_candidate(state, cue_ball, legal_targets)
        if fallback is None:
            return None

        selected = self._add_candidate_error(fallback)
        self.last_selected_candidate = selected
        return selected.shot

    def choose_ball_in_hand_position(self, state: GameState) -> pygame.Vector2 | None:
        """Choose a useful cue-ball placement after the opponent fouls."""
        cue_ball = state.cue_ball()
        if cue_ball is None or state.table is None:
            return None

        legal_targets = self._legal_targets(state)
        if not legal_targets:
            return self._fallback_ball_in_hand_position(state, cue_ball)
        if self.profile.name == "easy":
            return self._random_ball_in_hand_position(state, cue_ball)

        best_position: pygame.Vector2 | None = None
        best_score = float("-inf")
        for target in legal_targets:
            for pocket in state.table.pockets:
                target_to_pocket = pocket.position - target.position
                if target_to_pocket.length_squared() <= 1e-8:
                    continue

                pocket_dir = target_to_pocket.normalize()
                ghost_pos = target.position - pocket_dir * (target.radius * self.GHOST_BALL_FACTOR)
                if not self._point_inside_play_area(state, ghost_pos, cue_ball.radius):
                    continue

                blockers = [ball for ball in state.active_balls() if ball.number not in (0, target.number)]
                if self._path_blocked(target.position, pocket.position, blockers, target.radius * 0.8):
                    continue

                distances = (
                    (66.0, 92.0, 126.0, 166.0, 214.0, 276.0)
                    if self.profile.name == "insane"
                    else (82.0, 118.0, 158.0, 214.0)
                )
                lateral_offsets = (
                    (-42.0, -22.0, 0.0, 22.0, 42.0)
                    if self.profile.name == "insane"
                    else (0.0,)
                )
                normal = pygame.Vector2(-pocket_dir.y, pocket_dir.x)

                for distance in distances:
                    for lateral_offset in lateral_offsets:
                        position = ghost_pos - pocket_dir * distance + normal * lateral_offset
                        if not self._ball_in_hand_spot_clear(state, position, cue_ball.radius):
                            continue

                        cue_to_ghost = ghost_pos - position
                        if cue_to_ghost.length_squared() <= 1e-8:
                            continue
                        cut_quality = max(0.0, cue_to_ghost.normalize().dot(pocket_dir))
                        if cut_quality < self.profile.min_cut_quality:
                            continue
                        if self._path_blocked(position, ghost_pos, blockers, cue_ball.radius):
                            continue

                        score = (
                            cut_quality * 1700.0
                            - target_to_pocket.length() * 0.58
                            - distance * 0.12
                            - abs(lateral_offset) * 2.2
                            + (180.0 if target.number != 8 else 0.0)
                        )
                        if score > best_score:
                            best_position = position.copy()
                            best_score = score

        if best_position is not None:
            return best_position

        return self._fallback_ball_in_hand_position(state, cue_ball)

    def _random_ball_in_hand_position(
        self,
        state: GameState,
        cue_ball: Ball,
    ) -> pygame.Vector2 | None:
        """Pick a legal but not especially optimized cue-ball spot for easy CPU."""
        if state.table is None:
            return None

        rect = state.table.play_rect
        for _ in range(80):
            position = pygame.Vector2(
                self._rng.uniform(rect.left + cue_ball.radius, rect.right - cue_ball.radius),
                self._rng.uniform(rect.top + cue_ball.radius, rect.bottom - cue_ball.radius),
            )
            if self._ball_in_hand_spot_clear(state, position, cue_ball.radius):
                return position

        return self._fallback_ball_in_hand_position(state, cue_ball)

    def _fallback_ball_in_hand_position(
        self,
        state: GameState,
        cue_ball: Ball,
    ) -> pygame.Vector2 | None:
        """Find a legal cue-ball spot when no obvious offensive placement exists."""
        if state.table is None:
            return None

        legal_targets = self._legal_targets(state)
        rect = state.table.play_rect
        best_position: pygame.Vector2 | None = None
        best_score = -math.inf
        columns = 12 if self.profile.name == "insane" else 8
        rows = 7 if self.profile.name == "insane" else 5

        for col in range(columns):
            x = rect.left + cue_ball.radius + (rect.width - cue_ball.radius * 2) * (col + 0.5) / columns
            for row in range(rows):
                y = rect.top + cue_ball.radius + (rect.height - cue_ball.radius * 2) * (row + 0.5) / rows
                position = pygame.Vector2(x, y)
                if not self._ball_in_hand_spot_clear(state, position, cue_ball.radius):
                    continue

                score = 0.0
                if legal_targets:
                    nearest_distance = min((target.position - position).length() for target in legal_targets)
                    score -= nearest_distance
                score -= abs(position.y - rect.centery) * 0.08
                if score > best_score:
                    best_score = score
                    best_position = position

        return best_position

    def _plan_easy_shot(
        self,
        state: GameState,
        cue_ball: Ball,
        legal_targets: list[Ball],
    ) -> ShotPlan | None:
        """Plan an easy CPU shot with simple choices and deliberate imprecision."""
        direct_candidates = self._build_direct_candidates(state, cue_ball, legal_targets)
        if direct_candidates and self._rng.random() < self.profile.direct_attempt_probability:
            selected = self._select_from_top(direct_candidates)
        else:
            target = self._rng.choice(legal_targets)
            selected = self._contact_candidate(cue_ball, target, shot_type="contact")

        if selected is None:
            return None

        selected = self._add_candidate_error(selected)
        self.last_selected_candidate = selected
        return selected.shot

    def _plan_break_shot(self, state: GameState, cue_ball: Ball) -> ShotPlan:
        """Aim a simple forceful break at the center of the rack."""
        object_balls = [ball for ball in state.active_balls() if ball.number != 0]
        if not object_balls:
            return ShotPlan(direction=pygame.Vector2(1.0, 0.0), force=DEFAULT_FORCE)

        rack_center = pygame.Vector2(0.0, 0.0)
        for ball in object_balls:
            rack_center += ball.position
        rack_center /= len(object_balls)

        direction = rack_center - cue_ball.position
        if direction.length_squared() <= 1e-8:
            direction = pygame.Vector2(1.0, 0.0)
        force = 5200.0
        return ShotPlan(direction=direction.normalize(), force=min(MAX_FORCE, self.BOT_MAX_FORCE, force))

    def _legal_targets(self, state: GameState) -> list[Ball]:
        """Return object balls the current player may legally contact first."""
        return self._legal_targets_for_player(state, state.current_player_index)

    def _legal_targets_for_player(self, state: GameState, player_index: int) -> list[Ball]:
        """Return object balls the selected player may legally contact first."""
        if not (0 <= player_index < len(state.players)):
            return []

        player = state.players[player_index]
        active = [ball for ball in state.active_balls() if ball.number != 0]

        if player.group == "solid":
            remaining = [ball for ball in active if 1 <= ball.number <= 7]
            return remaining if remaining else [ball for ball in active if ball.number == 8]
        if player.group == "stripe":
            remaining = [ball for ball in active if 9 <= ball.number <= 15]
            return remaining if remaining else [ball for ball in active if ball.number == 8]

        return [ball for ball in active if ball.number != 8]

    def _build_ranked_candidates(
        self,
        state: GameState,
        cue_ball: Ball,
        legal_targets: list[Ball],
    ) -> list[ShotCandidate]:
        """Return all unique candidates this difficulty is allowed to consider."""
        candidates = self._build_direct_candidates(state, cue_ball, legal_targets)

        if self.profile.use_geometric_rails and state.table is not None:
            for target in legal_targets:
                for pocket in state.table.pockets:
                    candidates.extend(self._build_bank_candidates(state, cue_ball, target, pocket))
                    candidates.extend(self._build_kick_candidates(state, cue_ball, target, pocket))

        if self.profile.use_bruteforce_rails:
            candidates.extend(self._build_bruteforce_rail_candidates(state, cue_ball, legal_targets))

        return self._dedupe_candidates(candidates)

    def _build_direct_candidates(
        self,
        state: GameState,
        cue_ball: Ball,
        legal_targets: list[Ball],
    ) -> list[ShotCandidate]:
        """Return direct pocket candidates."""
        if state.table is None:
            return []

        candidates: list[ShotCandidate] = []
        for target in legal_targets:
            for pocket in state.table.pockets:
                if self.profile.name == "insane":
                    ghost_factors = self.INSANE_DIRECT_GHOST_FACTORS
                elif self.profile.use_simulation:
                    ghost_factors = self.HARD_DIRECT_GHOST_FACTORS
                else:
                    ghost_factors = (self.GHOST_BALL_FACTOR,)
                for ghost_factor in ghost_factors:
                    direct_candidate = self._build_direct_candidate(
                        state,
                        cue_ball,
                        target,
                        pocket,
                        ghost_factor=ghost_factor,
                    )
                    if direct_candidate is not None:
                        candidates.append(direct_candidate)

        return candidates

    def _select_from_top(self, candidates: list[ShotCandidate]) -> ShotCandidate:
        """Pick from the top-k candidates allowed by the difficulty."""
        choice_count = max(1, min(self.profile.top_choice_count, len(candidates)))
        top_candidates = self._top_candidates(candidates, choice_count)
        if not top_candidates:
            return candidates[0]
        if choice_count == 1:
            return top_candidates[0]
        return self._rng.choice(top_candidates)

    def _top_candidates(
        self,
        candidates: list[ShotCandidate],
        limit: int,
    ) -> list[ShotCandidate]:
        """Return up to limit highest-scored unique candidates."""
        selected: list[ShotCandidate] = []
        seen: set[tuple[float, float, int, int, str]] = set()

        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
            key = self._candidate_identity(candidate)
            if key in seen:
                continue
            seen.add(key)
            selected.append(candidate)
            if len(selected) >= limit:
                break

        return selected

    def _dedupe_candidates(self, candidates: list[ShotCandidate]) -> list[ShotCandidate]:
        """Keep the highest-scored option for each near-identical shot plan."""
        best_by_key: dict[tuple[float, float, int, int, str], ShotCandidate] = {}

        for candidate in candidates:
            key = self._candidate_identity(candidate)
            current = best_by_key.get(key)
            if current is not None and current.score >= candidate.score:
                continue
            best_by_key[key] = candidate

        return list(best_by_key.values())

    def _add_candidate_error(self, candidate: ShotCandidate) -> ShotCandidate:
        """Return a candidate with difficulty-based aim and force error applied."""
        shot = self._add_shot_error(candidate.shot)
        return replace(candidate, shot=shot)

    def _add_shot_error(
        self,
        shot: ShotPlan,
        aim_scale: float = 1.0,
        force_scale: float = 1.0,
    ) -> ShotPlan:
        """Apply difficulty-based random aim and force error."""
        direction = shot.direction.copy()
        if direction.length_squared() <= 1e-8:
            direction = pygame.Vector2(1.0, 0.0)

        aim_error = self.profile.aim_error_degrees * aim_scale
        if aim_error > 0.0:
            direction = direction.rotate(self._rng.uniform(-aim_error, aim_error))

        force = shot.force
        force_error = self.profile.force_error_fraction * force_scale
        if force_error > 0.0:
            force *= self._rng.uniform(1.0 - force_error, 1.0 + force_error)

        return ShotPlan(direction=direction.normalize(), force=self._clamp_force(force))

    def _build_direct_candidate(
        self,
        state: GameState,
        cue_ball: Ball,
        target: Ball,
        pocket: Pocket,
        ghost_factor: float | None = None,
    ) -> ShotCandidate | None:
        """Build a direct object-ball-to-pocket candidate."""
        target_to_pocket = pocket.position - target.position
        if target_to_pocket.length_squared() <= 1e-8:
            return None

        object_route = ShotRoute(
            first_direction=target_to_pocket.normalize(),
            points=(target.position.copy(), pocket.position.copy()),
            distance=target_to_pocket.length(),
            rails=(),
        )
        return self._build_candidate_from_object_route(
            state=state,
            cue_ball=cue_ball,
            target=target,
            pocket=pocket,
            object_route=object_route,
            shot_type="direct",
            base_score=1000.0,
            cue_distance_weight=0.35,
            object_distance_weight=0.25,
            rail_penalty=0.0,
            ghost_factor=ghost_factor,
        )

    def _build_bank_candidates(
        self,
        state: GameState,
        cue_ball: Ball,
        target: Ball,
        pocket: Pocket,
    ) -> list[ShotCandidate]:
        """Build object-ball bank-shot candidates with up to 3 rail touches."""
        candidates: list[ShotCandidate] = []
        for rails in self._rail_sequences(self.profile.max_bank_rails):
            object_route = self._build_reflection_route(
                state=state,
                start=target.position,
                end=pocket.position,
                rails=rails,
                radius=target.radius,
            )
            if object_route is None:
                continue

            candidate = self._build_candidate_from_object_route(
                state=state,
                cue_ball=cue_ball,
                target=target,
                pocket=pocket,
                object_route=object_route,
                shot_type="bank",
                base_score=850.0,
                cue_distance_weight=0.34,
                object_distance_weight=0.30,
                rail_penalty=125.0,
            )
            if candidate is not None:
                candidates.append(candidate)
        return candidates

    def _build_kick_candidates(
        self,
        state: GameState,
        cue_ball: Ball,
        target: Ball,
        pocket: Pocket,
    ) -> list[ShotCandidate]:
        """Build cue-ball kick-shot candidates with up to 3 rail touches."""
        target_to_pocket = pocket.position - target.position
        if target_to_pocket.length_squared() <= 1e-8:
            return []

        pocket_dir = target_to_pocket.normalize()
        ghost_pos = target.position - pocket_dir * (target.radius * self.GHOST_BALL_FACTOR)
        if not self._point_inside_play_area(state, ghost_pos, cue_ball.radius):
            return []

        blockers = [ball for ball in state.active_balls() if ball.number not in (0, target.number)]
        if self._path_blocked(target.position, pocket.position, blockers, target.radius * 0.8):
            return []

        candidates: list[ShotCandidate] = []
        for rails in self._rail_sequences(self.profile.max_kick_rails):
            cue_route = self._build_reflection_route(
                state=state,
                start=cue_ball.position,
                end=ghost_pos,
                rails=rails,
                radius=cue_ball.radius,
            )
            if cue_route is None:
                continue
            if self._polyline_blocked(cue_route.points, blockers, cue_ball.radius):
                continue

            force = self._estimate_force(
                cue_distance=cue_route.distance,
                pocket_distance=target_to_pocket.length(),
                cut_quality=0.72,
                rail_count=len(rails),
            )
            score = (
                760.0
                - cue_route.distance * 0.32
                - target_to_pocket.length() * 0.26
                - len(rails) * 145.0
            )
            candidates.append(
                ShotCandidate(
                    shot=ShotPlan(direction=cue_route.first_direction, force=force),
                    target_number=target.number,
                    pocket_position=pocket.position.copy(),
                    score=score,
                    shot_type="kick",
                    rail_sequence=rails,
                )
            )

        return candidates

    def _build_candidate_from_object_route(
        self,
        state: GameState,
        cue_ball: Ball,
        target: Ball,
        pocket: Pocket,
        object_route: ShotRoute,
        shot_type: str,
        base_score: float,
        cue_distance_weight: float,
        object_distance_weight: float,
        rail_penalty: float,
        ghost_factor: float | None = None,
    ) -> ShotCandidate | None:
        """Build a cue-ball-to-target candidate from an object-ball route."""
        pocket_dir = object_route.first_direction
        factor = self.GHOST_BALL_FACTOR if ghost_factor is None else ghost_factor
        ghost_pos = target.position - pocket_dir * (target.radius * factor)
        if not self._point_inside_play_area(state, ghost_pos, cue_ball.radius):
            return None

        cue_to_ghost = ghost_pos - cue_ball.position
        if cue_to_ghost.length_squared() <= 1e-8:
            return None

        blockers = [ball for ball in state.active_balls() if ball.number not in (0, target.number)]
        if self._path_blocked(cue_ball.position, ghost_pos, blockers, cue_ball.radius):
            return None
        if self._polyline_blocked(object_route.points, blockers, target.radius * 0.8):
            return None

        cue_dir = cue_to_ghost.normalize()
        cut_quality = max(0.0, cue_dir.dot(pocket_dir))
        if cut_quality < self.profile.min_cut_quality:
            return None

        cue_distance = cue_to_ghost.length()
        force = self._estimate_force(
            cue_distance=cue_distance,
            pocket_distance=object_route.distance,
            cut_quality=cut_quality,
            rail_count=len(object_route.rails),
        )
        score = (
            cut_quality * base_score
            - cue_distance * cue_distance_weight
            - object_route.distance * object_distance_weight
            - len(object_route.rails) * rail_penalty
        )

        return ShotCandidate(
            shot=ShotPlan(direction=cue_dir, force=force),
            target_number=target.number,
            pocket_position=pocket.position.copy(),
            score=score,
            shot_type=shot_type,
            rail_sequence=object_route.rails,
        )

    def _fallback_contact_candidate(
        self,
        state: GameState,
        cue_ball: Ball,
        legal_targets: list[Ball],
    ) -> ShotCandidate | None:
        """Return a simple legal-contact candidate when no pocket route is clear."""
        best_candidate: ShotCandidate | None = None
        best_priority = float("-inf")
        for target in legal_targets:
            direction = target.position - cue_ball.position
            if direction.length_squared() <= 1e-8:
                continue
            blockers = [ball for ball in state.active_balls() if ball.number not in (0, target.number)]
            blocked = self._path_blocked(cue_ball.position, target.position, blockers, cue_ball.radius)
            candidate = self._contact_candidate(cue_ball, target, shot_type="contact")
            if candidate is None:
                continue
            priority = candidate.score + (420.0 if not blocked else 0.0)
            if priority > best_priority:
                best_candidate = candidate
                best_priority = priority

        if best_candidate is not None:
            return best_candidate

        nearest = min(legal_targets, key=lambda ball: (ball.position - cue_ball.position).length_squared())
        return self._contact_candidate(cue_ball, nearest, shot_type="contact")

    def _contact_candidate(
        self,
        cue_ball: Ball,
        target: Ball,
        shot_type: str,
    ) -> ShotCandidate | None:
        """Build a candidate whose only goal is a legal first contact."""
        direction = target.position - cue_ball.position
        if direction.length_squared() <= 1e-8:
            return None
        distance = direction.length()
        force = self._clamp_force(max(DEFAULT_FORCE, 760.0 + distance * 0.78))
        return ShotCandidate(
            shot=ShotPlan(direction=direction.normalize(), force=force),
            target_number=target.number,
            pocket_position=None,
            score=120.0 - distance * 0.1,
            shot_type=shot_type,
            rail_sequence=(),
        )

    def _select_simulated_candidate(
        self,
        state: GameState,
        candidates: list[ShotCandidate],
    ) -> ShotCandidate:
        """Use physics rollouts to pick the best whole-table result."""
        if not candidates:
            raise ValueError("cannot simulate an empty candidate list")

        results = self._simulate_candidate_group(state, candidates)
        pocketing_result = self._best_pocketing_result(results)
        if pocketing_result is not None:
            return pocketing_result.candidate

        if results:
            best_result = self._best_simulated_result(results)
            candidate = best_result.candidate
            if best_result.legal_pocketed_count == 0:
                candidate = replace(
                    candidate,
                    pocket_position=None,
                    shot_type="safety",
                    rail_sequence=(),
                )
            return candidate

        return candidates[0]

    def _simulate_candidate_group(
        self,
        state: GameState,
        candidates: list[ShotCandidate],
    ) -> list[SimulatedShotResult]:
        """Simulate a candidate group with optional aim and force refinement."""
        if not candidates:
            return []

        results: list[SimulatedShotResult] = []
        simulation_pool = self._simulation_candidate_pool(candidates)
        scored_base_candidates: list[tuple[float, ShotCandidate]] = []

        for candidate in simulation_pool:
            adjusted = self._adjust_candidate(candidate, 0.0, 1.0)
            result = self._simulate_candidate_result(state, adjusted)
            results.append(result)
            scored_base_candidates.append((result.score, result.candidate))

        scored_base_candidates.sort(key=lambda item: item[0], reverse=True)
        found_pocketing_line = any(
            result.legal_pocketed_count > 0 and not result.foul
            for result in results
        )
        refine_angles = self.profile.refine_angles if found_pocketing_line else (-0.4, 0.0, 0.4)
        refine_force_scales = self.profile.refine_force_scales if found_pocketing_line else (0.96, 1.0, 1.06)
        refinement_limit = 3 if found_pocketing_line else 2

        for candidate in self._refinement_candidates(scored_base_candidates):
            if refinement_limit <= 0:
                break
            refinement_limit -= 1
            for angle in refine_angles:
                for force_scale in refine_force_scales:
                    if abs(angle) <= 1e-8 and abs(force_scale - 1.0) <= 1e-8:
                        continue
                    adjusted = self._adjust_candidate(candidate, angle, force_scale)
                    results.append(self._simulate_candidate_result(state, adjusted))

        return results

    @staticmethod
    def _result_priority(result: SimulatedShotResult) -> float:
        """Return a single priority value for simulated rollout ranking."""
        return (
            result.score
            + (100000.0 if result.pocketed_target else 0.0)
            + result.legal_pocketed_count * 10000.0
        )

    def _best_pocketing_result(self, results: list[SimulatedShotResult]) -> SimulatedShotResult | None:
        """Return the best rollout that actually pockets a legal ball."""
        pocketing_results = [
            result
            for result in results
            if result.legal_pocketed_count > 0 and not result.foul
        ]
        if not pocketing_results:
            return None
        return max(pocketing_results, key=self._result_priority)

    @staticmethod
    def _best_simulated_result(results: list[SimulatedShotResult]) -> SimulatedShotResult:
        """Return the highest-scored simulated rollout."""
        return max(results, key=lambda result: result.score)

    def _simulation_candidate_pool(self, candidates: list[ShotCandidate]) -> list[ShotCandidate]:
        """Return top-k candidates worth spending physics rollouts on."""
        pool_size = max(1, min(self.profile.simulation_candidates, len(candidates)))
        pool = self._top_candidates(candidates, pool_size)
        seen = {self._candidate_identity(candidate) for candidate in pool}

        extras_by_type = {"direct": 5, "bank": 3, "kick": 3, "kick-bank": 1}
        for shot_type, limit in extras_by_type.items():
            typed_candidates = [
                candidate
                for candidate in candidates
                if candidate.shot_type == shot_type
            ]
            for candidate in self._top_candidates(typed_candidates, limit):
                key = self._candidate_identity(candidate)
                if key in seen:
                    continue
                pool.append(candidate)
                seen.add(key)

        return pool

    def _refinement_candidates(
        self,
        scored_base_candidates: list[tuple[float, ShotCandidate]],
    ) -> list[ShotCandidate]:
        """Return the base candidates that deserve fine aim/force tweaks."""
        candidates: list[ShotCandidate] = []
        seen: set[tuple[float, float, int, int, str]] = set()

        def add(candidate: ShotCandidate) -> None:
            key = self._candidate_identity(candidate)
            if key in seen:
                return
            seen.add(key)
            candidates.append(candidate)

        for _, candidate in scored_base_candidates[:2]:
            add(candidate)

        for shot_type in ("direct", "bank", "kick", "kick-bank"):
            typed_candidates = [
                candidate
                for _, candidate in scored_base_candidates
                if candidate.shot_type == shot_type
            ]
            for candidate in typed_candidates[:1]:
                add(candidate)

        return candidates[:4]

    def _candidate_identity(self, candidate: ShotCandidate) -> tuple[float, float, int, int, str]:
        """Return a compact identity for near-identical candidate shots."""
        return (
            round(candidate.shot.direction.x, 3),
            round(candidate.shot.direction.y, 3),
            int(round(candidate.shot.force / 10.0)),
            candidate.target_number,
            candidate.shot_type,
        )

    def _adjust_candidate(
        self,
        candidate: ShotCandidate,
        angle_degrees: float,
        force_scale: float,
    ) -> ShotCandidate:
        """Return a candidate with deterministic aim/force refinement applied."""
        direction = candidate.shot.direction.copy()
        if direction.length_squared() <= 1e-8:
            direction = pygame.Vector2(1.0, 0.0)
        if abs(angle_degrees) > 1e-8:
            direction = direction.rotate(angle_degrees)

        shot = ShotPlan(
            direction=direction.normalize(),
            force=self._clamp_force(candidate.shot.force * force_scale),
        )
        return replace(candidate, shot=shot)

    def _simulate_candidate_score(self, state: GameState, candidate: ShotCandidate) -> float:
        """Run a copied physics turn and return a strategic score."""
        return self._simulate_candidate_result(state, candidate).score

    def _simulate_candidate_result(
        self,
        state: GameState,
        candidate: ShotCandidate,
    ) -> SimulatedShotResult:
        """Run a copied physics turn and return a strategic result."""
        simulated = deepcopy(state)
        turn_manager = TurnManager(PhysicsEngine(), RulesEngine())
        turn_manager.start_shot(simulated, candidate.shot)
        if not simulated.turn.shot_in_progress:
            return SimulatedShotResult(
                candidate=replace(candidate, score=-100000.0),
                score=-100000.0,
                legal_pocketed_count=0,
                pocketed_target=False,
                foul=True,
            )

        evaluation: ShotEvaluation | None = None
        for _ in range(self.SIMULATION_STEPS):
            evaluation = turn_manager.update_active_shot(simulated, self.SIMULATION_DT)
            if evaluation is not None:
                break

        if evaluation is None:
            score = -20000.0 + candidate.score * 0.02
            return SimulatedShotResult(
                candidate=replace(candidate, score=score),
                score=score,
                legal_pocketed_count=0,
                pocketed_target=False,
                foul=True,
            )

        score = self._score_simulated_result(state, simulated, candidate, evaluation)
        legal_pocketed = self._legal_pocketed_numbers(state, simulated)
        return SimulatedShotResult(
            candidate=replace(candidate, score=score),
            score=score,
            legal_pocketed_count=len(legal_pocketed),
            pocketed_target=candidate.target_number in legal_pocketed,
            foul=evaluation.foul,
        )

    def _legal_pocketed_numbers(self, original: GameState, simulated: GameState) -> list[int]:
        """Return legal target balls pocketed by a simulated shot."""
        legal_numbers = {ball.number for ball in self._legal_targets(original)}
        return [number for number in simulated.turn.pocketed_numbers if number in legal_numbers]

    def _score_simulated_result(
        self,
        original: GameState,
        simulated: GameState,
        candidate: ShotCandidate,
        evaluation: ShotEvaluation,
    ) -> float:
        """Score a simulated result using rules outcome and pocketed balls."""
        player_index = original.current_player_index
        if evaluation.winner_index == player_index:
            return 100000.0 + candidate.score
        if evaluation.winner_index is not None:
            return -100000.0 + candidate.score * 0.02

        legal_numbers = {ball.number for ball in self._legal_targets(original)}
        pocketed_numbers = [number for number in simulated.turn.pocketed_numbers if number != 0]
        first_contact = self._first_contact_number(simulated.turn.events)
        legal_pocketed = [number for number in pocketed_numbers if number in legal_numbers]

        score = candidate.score * 0.08
        if first_contact in legal_numbers:
            score += 760.0
        elif first_contact is None:
            score -= 3600.0
        else:
            score -= 8600.0

        off_group_pocketed = [
            number
            for number in pocketed_numbers
            if number not in legal_numbers and number != 8
        ]
        score += len(legal_pocketed) * 7200.0
        if candidate.target_number in legal_pocketed:
            score += 2600.0
        score -= len(off_group_pocketed) * 1400.0

        if candidate.pocket_position is not None and not legal_pocketed:
            target_ball = self._ball_by_number(simulated, candidate.target_number)
            if target_ball is not None and not target_ball.pocketed:
                miss_distance = (target_ball.position - candidate.pocket_position).length()
                score += max(0.0, 1200.0 - miss_distance * 10.0)
            score -= 4200.0

        if 8 in pocketed_numbers:
            score -= 9000.0
        if 0 in simulated.turn.pocketed_numbers:
            score -= 7400.0

        if evaluation.foul:
            score -= 12000.0
        else:
            score += 420.0

        if evaluation.keep_turn:
            score += 3000.0
            score += self._next_shot_quality_bonus(simulated, player_index)
        elif legal_pocketed:
            score += 650.0
        elif not evaluation.foul and simulated.current_player_index != player_index:
            score += self._safety_score(simulated)

        cue_ball = simulated.cue_ball()
        if cue_ball is not None and original.table is not None:
            table_center = pygame.Vector2(original.table.play_rect.center)
            score -= (cue_ball.position - table_center).length() * 0.015

        return score

    def _next_shot_quality_bonus(self, state: GameState, player_index: int) -> float:
        """Score how well a successful simulated shot leaves the next shot."""
        if state.current_player_index != player_index:
            return 0.0

        cue_ball = state.cue_ball()
        if cue_ball is None:
            return 0.0

        legal_targets = self._legal_targets_for_player(state, player_index)
        direct_quality = self._direct_pot_quality(state, cue_ball, legal_targets)
        return min(2600.0, direct_quality * 0.82)

    def _safety_score(self, state: GameState) -> float:
        """Score a miss by how little it gives the incoming opponent."""
        if state.table is None:
            return 0.0

        cue_ball = state.cue_ball()
        if cue_ball is None:
            return 0.0

        legal_targets = self._legal_targets(state)
        if not legal_targets:
            return 0.0

        nearest_target_distance = min((target.position - cue_ball.position).length() for target in legal_targets)
        opponent_direct_quality = self._direct_pot_quality(state, cue_ball, legal_targets)
        rect = state.table.play_rect
        rail_distance = min(
            cue_ball.position.x - rect.left,
            rect.right - cue_ball.position.x,
            cue_ball.position.y - rect.top,
            rect.bottom - cue_ball.position.y,
        )

        score = min(900.0, nearest_target_distance * 0.95)
        score += max(0.0, 2300.0 - opponent_direct_quality * 0.78)
        if rail_distance <= cue_ball.radius * 2.6:
            score += 420.0
        return score

    def _direct_pot_quality(
        self,
        state: GameState,
        cue_ball: Ball,
        legal_targets: list[Ball],
    ) -> float:
        """Return a lightweight estimate of direct pocketing chances."""
        if state.table is None or not legal_targets:
            return 0.0

        candidates: list[ShotCandidate] = []
        for target in legal_targets:
            for pocket in state.table.pockets:
                candidate = self._build_direct_candidate(
                    state,
                    cue_ball,
                    target,
                    pocket,
                    ghost_factor=self.GHOST_BALL_FACTOR,
                )
                if candidate is not None:
                    candidates.append(candidate)

        quality = 0.0
        weight = 1.0
        for candidate in self._top_candidates(candidates, 3):
            quality += max(0.0, candidate.score) * weight
            weight *= 0.55
        return quality

    @staticmethod
    def _ball_by_number(state: GameState, number: int) -> Ball | None:
        """Return a ball by number from state."""
        for ball in state.balls:
            if ball.number == number:
                return ball
        return None

    @staticmethod
    def _first_contact_number(events: list[PhysicsEvent]) -> int | None:
        """Return the first object ball contacted by the cue ball."""
        for event in events:
            if event.event_type != "ball_collision":
                continue
            if event.ball_number == 0 and event.other_ball_number is not None:
                return event.other_ball_number
            if event.other_ball_number == 0:
                return event.ball_number
        return None

    def _build_bruteforce_rail_candidates(
        self,
        state: GameState,
        cue_ball: Ball,
        legal_targets: list[Ball],
    ) -> list[ShotCandidate]:
        """Sweep 360 cue angles and return discovered bank/kick routes."""
        candidates: list[ShotCandidate] = []
        legal_numbers = {ball.number for ball in legal_targets}
        all_object_balls = [ball for ball in state.active_balls() if ball.number != 0]

        step = max(1, self.profile.brute_force_step)
        for degree in range(0, self.BRUTE_FORCE_DEGREES, step):
            radians = math.radians(degree)
            direction = pygame.Vector2(math.cos(radians), math.sin(radians))
            cue_hit = self._trace_cue_ray_to_first_ball(
                state=state,
                cue_ball=cue_ball,
                direction=direction,
                object_balls=all_object_balls,
                legal_numbers=legal_numbers,
            )
            if cue_hit is None:
                continue

            self._add_bruteforce_candidates_for_hit(state, cue_hit, candidates)

        return candidates

    def _add_bruteforce_candidates_for_hit(
        self,
        state: GameState,
        cue_hit: CueRayHit,
        candidates: list[ShotCandidate],
    ) -> None:
        """Create scored pocket routes from one brute-force cue-ball hit."""
        if state.table is None:
            return

        blockers = [
            ball
            for ball in state.active_balls()
            if ball.number not in (0, cue_hit.target.number)
        ]

        for pocket in state.table.pockets:
            for object_route in self._object_routes_to_pocket(state, cue_hit.target, pocket):
                cue_rail_count = len(cue_hit.cue_rails)
                object_rail_count = len(object_route.rails)

                if cue_rail_count == 0 and object_rail_count == 0:
                    continue

                alignment = cue_hit.object_direction.dot(object_route.first_direction)
                if alignment < self.profile.route_alignment_min:
                    continue

                if self._polyline_blocked(object_route.points, blockers, cue_hit.target.radius * 0.8):
                    continue

                total_rails = cue_rail_count + object_rail_count
                shot_type = self._shot_type_from_rails(cue_rail_count, object_rail_count)
                route_distance = cue_hit.cue_distance + object_route.distance
                force = self._estimate_force(
                    cue_distance=cue_hit.cue_distance,
                    pocket_distance=object_route.distance,
                    cut_quality=alignment,
                    rail_count=total_rails,
                )
                score = (
                    alignment * 900.0
                    - cue_hit.cue_distance * 0.24
                    - object_route.distance * 0.28
                    - cue_rail_count * 115.0
                    - object_rail_count * 130.0
                    - route_distance * 0.04
                )

                candidates.append(
                    ShotCandidate(
                        shot=ShotPlan(
                            direction=(cue_hit.cue_points[1] - cue_hit.cue_points[0]).normalize(),
                            force=force,
                        ),
                        target_number=cue_hit.target.number,
                        pocket_position=pocket.position.copy(),
                        score=score,
                        shot_type=shot_type,
                        rail_sequence=(*cue_hit.cue_rails, *object_route.rails),
                    ),
                )

    def _object_routes_to_pocket(
        self,
        state: GameState,
        target: Ball,
        pocket: Pocket,
    ) -> list[ShotRoute]:
        """Return direct and bank object-ball routes to one pocket."""
        routes: list[ShotRoute] = []
        target_to_pocket = pocket.position - target.position
        if target_to_pocket.length_squared() > 1e-8:
            routes.append(
                ShotRoute(
                    first_direction=target_to_pocket.normalize(),
                    points=(target.position.copy(), pocket.position.copy()),
                    distance=target_to_pocket.length(),
                    rails=(),
                )
            )

        for rails in self._rail_sequences(self.profile.max_bank_rails):
            route = self._build_reflection_route(
                state=state,
                start=target.position,
                end=pocket.position,
                rails=rails,
                radius=target.radius,
            )
            if route is not None:
                routes.append(route)

        return routes

    @staticmethod
    def _shot_type_from_rails(cue_rail_count: int, object_rail_count: int) -> str:
        """Return shot type label from cue-ball and object-ball rail counts."""
        if cue_rail_count > 0 and object_rail_count > 0:
            return "kick-bank"
        if cue_rail_count > 0:
            return "kick"
        return "bank"

    def _trace_cue_ray_to_first_ball(
        self,
        state: GameState,
        cue_ball: Ball,
        direction: pygame.Vector2,
        object_balls: list[Ball],
        legal_numbers: set[int],
    ) -> CueRayHit | None:
        """Trace one brute-force aim ray through up to 3 cushion touches."""
        current = cue_ball.position.copy()
        travel = direction.normalize()
        points = [current.copy()]
        rails: list[str] = []

        for _ in range(self.profile.max_kick_rails + 1):
            next_rail_hit = self._next_rail_hit(state, current, travel, cue_ball.radius)
            rail_distance = math.inf
            if next_rail_hit is not None:
                _, rail_point = next_rail_hit
                rail_distance = (rail_point - current).length()

            ball_hit = self._first_ball_hit_on_ray(
                current=current,
                direction=travel,
                balls=object_balls,
                cue_radius=cue_ball.radius,
                max_distance=rail_distance,
            )
            if ball_hit is not None:
                target, hit_position = ball_hit
                if target.number not in legal_numbers:
                    return None

                object_direction = target.position - hit_position
                if object_direction.length_squared() <= 1e-8:
                    object_direction = travel
                else:
                    object_direction = object_direction.normalize()

                points.append(hit_position.copy())
                return CueRayHit(
                    target=target,
                    hit_position=hit_position,
                    object_direction=object_direction,
                    cue_points=tuple(points),
                    cue_distance=self._polyline_distance(tuple(points)),
                    cue_rails=tuple(rails),
                )

            if next_rail_hit is None or len(rails) >= self.profile.max_kick_rails:
                return None

            rail, rail_point = next_rail_hit
            rails.append(rail)
            points.append(rail_point.copy())
            travel = self._reflect_direction(travel, rail)
            current = rail_point + travel * 0.001

        return None

    def _first_ball_hit_on_ray(
        self,
        current: pygame.Vector2,
        direction: pygame.Vector2,
        balls: list[Ball],
        cue_radius: float,
        max_distance: float,
    ) -> tuple[Ball, pygame.Vector2] | None:
        """Return the first ball intersected by a cue-ball center ray."""
        nearest: tuple[float, Ball, pygame.Vector2] | None = None
        for ball in balls:
            hit_distance = self._ray_ball_hit_distance(current, direction, ball, cue_radius)
            if hit_distance is None or hit_distance >= max_distance:
                continue

            hit_position = current + direction * hit_distance
            if nearest is None or hit_distance < nearest[0]:
                nearest = (hit_distance, ball, hit_position)

        if nearest is None:
            return None

        _, ball, hit_position = nearest
        return ball, hit_position

    @staticmethod
    def _ray_ball_hit_distance(
        current: pygame.Vector2,
        direction: pygame.Vector2,
        ball: Ball,
        cue_radius: float,
    ) -> float | None:
        """Return cue-center travel distance to first contact with ball."""
        to_ball = ball.position - current
        projection = to_ball.dot(direction)
        if projection <= 0.0:
            return None

        closest = current + direction * projection
        clearance = cue_radius + ball.radius
        miss_sq = (ball.position - closest).length_squared()
        if miss_sq > clearance * clearance:
            return None

        offset = math.sqrt(max(0.0, clearance * clearance - miss_sq))
        hit_distance = projection - offset
        if hit_distance <= 1e-6:
            return None
        return hit_distance

    def _estimate_force(
        self,
        cue_distance: float,
        pocket_distance: float,
        cut_quality: float,
        rail_count: int = 0,
    ) -> float:
        """Estimate shot force from route length, cut angle, and rail count."""
        bounded_rails = min(rail_count, 3)
        rail_bonus = (0.0, 240.0, 540.0, 900.0)[bounded_rails]
        force = (
            500.0
            + cue_distance * 1.02
            + pocket_distance * 1.15
            + (1.0 - cut_quality) * 460.0
            + rail_bonus
        )

        if rail_count > 0:
            route_distance = cue_distance + pocket_distance
            rail_floor = 1150.0 + route_distance * 0.82 + bounded_rails * 250.0
            force = max(force, rail_floor)

        return self._clamp_force(force)

    def _clamp_force(self, force: float) -> float:
        """Clamp a generated shot force to playable cue bounds."""
        return max(MIN_FORCE, min(min(MAX_FORCE, self.BOT_MAX_FORCE), force))

    def _rail_sequences(self, max_rails: int) -> list[tuple[str, ...]]:
        """Return bounded rail-touch sequences for bank and kick search."""
        cached = self._rail_sequence_cache.get(max_rails)
        if cached is not None:
            return list(cached)

        sequences: list[tuple[str, ...]] = []
        for rail_count in range(1, max_rails + 1):
            for rails in product(self.RAILS, repeat=rail_count):
                if self._has_repeated_neighbor(rails):
                    continue
                sequences.append(tuple(rails))
        self._rail_sequence_cache[max_rails] = tuple(sequences)
        return sequences

    @staticmethod
    def _has_repeated_neighbor(rails: tuple[str, ...]) -> bool:
        """Return True when a route asks for the same rail twice in a row."""
        return any(rails[index] == rails[index + 1] for index in range(len(rails) - 1))

    def _build_reflection_route(
        self,
        state: GameState,
        start: pygame.Vector2,
        end: pygame.Vector2,
        rails: tuple[str, ...],
        radius: float,
    ) -> ShotRoute | None:
        """Build and validate a multi-rail route using mirror geometry."""
        mirrored_end = end.copy()
        for rail in reversed(rails):
            mirrored_end = self._reflect_point(state, mirrored_end, rail, radius)

        first_vector = mirrored_end - start
        if first_vector.length_squared() <= 1e-8:
            return None

        first_direction = first_vector.normalize()
        trace = self._trace_rail_sequence(state, start, first_direction, rails, radius)
        if trace is None:
            return None

        touch_points, final_direction = trace
        final_start = touch_points[-1] if touch_points else start
        final_segment = end - final_start
        if final_segment.length_squared() <= 1e-8:
            return None
        if final_direction.dot(final_segment.normalize()) < 0.94:
            return None

        points = (start.copy(), *touch_points, end.copy())
        distance = self._polyline_distance(points)
        return ShotRoute(
            first_direction=first_direction,
            points=points,
            distance=distance,
            rails=rails,
        )

    def _trace_rail_sequence(
        self,
        state: GameState,
        start: pygame.Vector2,
        direction: pygame.Vector2,
        rails: tuple[str, ...],
        radius: float,
    ) -> tuple[tuple[pygame.Vector2, ...], pygame.Vector2] | None:
        """Ray-cast a route and ensure the rails are touched in order."""
        current = start.copy()
        travel = direction.normalize()
        touch_points: list[pygame.Vector2] = []

        for expected_rail in rails:
            next_hit = self._next_rail_hit(state, current, travel, radius)
            if next_hit is None:
                return None

            rail, hit_point = next_hit
            if rail != expected_rail:
                return None

            touch_points.append(hit_point)
            travel = self._reflect_direction(travel, rail)
            current = hit_point + travel * 0.001

        return tuple(touch_points), travel

    def _next_rail_hit(
        self,
        state: GameState,
        start: pygame.Vector2,
        direction: pygame.Vector2,
        radius: float,
    ) -> tuple[str, pygame.Vector2] | None:
        """Return the first cushion hit by a moving ball center."""
        if state.table is None:
            return None

        candidates: list[tuple[float, str, pygame.Vector2]] = []
        rect = state.table.play_rect
        lines = {
            "left": rect.left + radius,
            "right": rect.right - radius,
            "top": rect.top + radius,
            "bottom": rect.bottom - radius,
        }

        if direction.x < -1e-8:
            t = (lines["left"] - start.x) / direction.x
            self._add_rail_hit_candidate(candidates, state, t, "left", start, direction, radius)
        elif direction.x > 1e-8:
            t = (lines["right"] - start.x) / direction.x
            self._add_rail_hit_candidate(candidates, state, t, "right", start, direction, radius)

        if direction.y < -1e-8:
            t = (lines["top"] - start.y) / direction.y
            self._add_rail_hit_candidate(candidates, state, t, "top", start, direction, radius)
        elif direction.y > 1e-8:
            t = (lines["bottom"] - start.y) / direction.y
            self._add_rail_hit_candidate(candidates, state, t, "bottom", start, direction, radius)

        if not candidates:
            return None

        _, rail, point = min(candidates, key=lambda item: item[0])
        return rail, point

    def _add_rail_hit_candidate(
        self,
        candidates: list[tuple[float, str, pygame.Vector2]],
        state: GameState,
        t: float,
        rail: str,
        start: pygame.Vector2,
        direction: pygame.Vector2,
        radius: float,
    ) -> None:
        """Append a valid finite-table rail hit candidate."""
        if t <= 1e-6:
            return

        point = start + direction * t
        if self._rail_hit_inside_table(state, point, rail, radius):
            candidates.append((t, rail, point))

    def _rail_hit_inside_table(
        self,
        state: GameState,
        point: pygame.Vector2,
        rail: str,
        radius: float,
    ) -> bool:
        """Return True when a rail touch point sits on the playable cushion."""
        if state.table is None:
            return False

        rect = state.table.play_rect
        tolerance = 1.0
        if rail in ("left", "right"):
            return rect.top + radius - tolerance <= point.y <= rect.bottom - radius + tolerance
        return rect.left + radius - tolerance <= point.x <= rect.right - radius + tolerance

    def _reflect_point(
        self,
        state: GameState,
        point: pygame.Vector2,
        rail: str,
        radius: float,
    ) -> pygame.Vector2:
        """Reflect a point across a cushion line for unfolded-table routing."""
        if state.table is None:
            return point.copy()

        rect = state.table.play_rect
        if rail == "left":
            x = rect.left + radius
            return pygame.Vector2(2.0 * x - point.x, point.y)
        if rail == "right":
            x = rect.right - radius
            return pygame.Vector2(2.0 * x - point.x, point.y)
        if rail == "top":
            y = rect.top + radius
            return pygame.Vector2(point.x, 2.0 * y - point.y)
        if rail == "bottom":
            y = rect.bottom - radius
            return pygame.Vector2(point.x, 2.0 * y - point.y)
        return point.copy()

    @staticmethod
    def _reflect_direction(direction: pygame.Vector2, rail: str) -> pygame.Vector2:
        """Reflect a velocity direction after a cushion touch."""
        if rail in ("left", "right"):
            return pygame.Vector2(-direction.x, direction.y).normalize()
        return pygame.Vector2(direction.x, -direction.y).normalize()

    def _point_inside_play_area(self, state: GameState, point: pygame.Vector2, margin: float) -> bool:
        """Return True when point is safely inside the playable rectangle."""
        if state.table is None:
            return False
        rect = state.table.play_rect
        return (
            rect.left + margin <= point.x <= rect.right - margin
            and rect.top + margin <= point.y <= rect.bottom - margin
        )

    def _ball_in_hand_spot_clear(self, state: GameState, point: pygame.Vector2, radius: float) -> bool:
        """Return True when the cue ball may be placed at point."""
        if state.table is None or not self._point_inside_play_area(state, point, radius):
            return False

        for pocket in state.table.pockets:
            if (pocket.position - point).length_squared() < (pocket.radius + radius * 0.55) ** 2:
                return False

        for ball in state.active_balls():
            if ball.number == 0:
                continue
            clearance = ball.radius + radius + 2.0
            if (ball.position - point).length_squared() < clearance * clearance:
                return False

        return True

    def _polyline_blocked(
        self,
        points: tuple[pygame.Vector2, ...],
        blockers: list[Ball],
        clearance: float,
    ) -> bool:
        """Return True when any segment in a multi-segment route is blocked."""
        for index in range(len(points) - 1):
            if self._path_blocked(points[index], points[index + 1], blockers, clearance):
                return True
        return False

    @staticmethod
    def _polyline_distance(points: tuple[pygame.Vector2, ...]) -> float:
        """Return total length of a polyline."""
        distance = 0.0
        for index in range(len(points) - 1):
            distance += (points[index + 1] - points[index]).length()
        return distance

    def _path_blocked(
        self,
        start: pygame.Vector2,
        end: pygame.Vector2,
        blockers: list[Ball],
        clearance: float,
    ) -> bool:
        """Return True if any ball intersects a shot path segment."""
        segment = end - start
        seg_len_sq = segment.length_squared()
        if seg_len_sq <= 1e-8:
            return True

        for blocker in blockers:
            radius = blocker.radius * self.PATH_CLEARANCE_FACTOR + clearance * 0.15
            t = (blocker.position - start).dot(segment) / seg_len_sq
            t = max(0.0, min(1.0, t))
            closest = start + segment * t
            if (blocker.position - closest).length_squared() < radius * radius:
                return True
        return False
