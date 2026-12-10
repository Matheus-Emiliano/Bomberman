"""ScoutAgent: política do TankGrid que usa SÓ a observação (41, 15, 15).

Segue o formato do torneio descrito no RULES.md:

- entrada: observação canônica do time (o vermelho já vem espelhado);
- saída: inteiro 0..80, com move = a // 9 e shoot = a % 9;
- upgrade automático (o jogo escolhe atributos e classes).

Não acessa `game`, `tank` nem nenhum estado fora da observação. Interface
compatível com `tankgrid.agents.PolicyBot`: `act(obs, greedy=True) -> int` e
`reset(seed=None)`.
"""
from __future__ import annotations

import math

import numpy as np

# Direções 1..8 (E, NE, N, NO, O, SO, S, SE); y cresce para baixo.
DIRS = ((0, 0), (1, 0), (1, -1), (0, -1), (-1, -1),
        (-1, 0), (-1, 1), (0, 1), (1, 1))

# Canais espaciais
WALL, SHAPE, INVADER, ALLY, ENEMY = 0, 1, 2, 3, 4
T_OURS, T_THEIRS, T_NEUTRAL = 7, 8, 9
B_OURS, B_THEIRS = 12, 13
BULLET_ENEMY = 11
# Canais escalares (todos constantes no plano)
S_HP, S_LEVEL, S_TIME = 16, 17, 22
S_X, S_Y = 24, 25
S_OWNER = 26            # 26, 27, 28: dono de cada torre (+1 nossa, -1 deles)
S_TOWER = 29            # 29..34: (dx, dy) de cada torre, normalizados
S_PTS_RANGE = 40        # pontos em alcance

FARM_UNTIL_LEVEL = 5
RETREAT_HP = 0.4
HEALED_HP = 0.8
W, H = 48, 30


def _qdir(dx: float, dy: float) -> int:
    if dx == 0 and dy == 0:
        return 0
    k = int(round(math.atan2(-dy, dx) / (math.pi / 4))) % 8
    return k + 1


def _misalign(dx: int, dy: int) -> int:
    ax, ay = abs(dx), abs(dy)
    return min(ax, ay, abs(ax - ay))


class ScoutAgent:
    name = "scout-agent"
    on_policy = False

    def __init__(self, seed=None, noise: float = 0.15):
        self.rng = np.random.default_rng(seed)
        self.noise = float(noise)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ #
    def act(self, obs, greedy: bool = True) -> int:
        v = obs.shape[1]
        c = v // 2
        hp = float(obs[S_HP, c, c])
        level = float(obs[S_LEVEL, c, c]) * 15.0
        t = float(obs[S_TIME, c, c])
        x = float(obs[S_X, c, c]) * (W - 1)
        reach = min(c, 8 + 2 * int(round(float(obs[S_PTS_RANGE, c, c]) * 5)))
        on_own_base = obs[B_OURS, c, c] > 0

        farming = level < FARM_UNTIL_LEVEL and t < 0.4
        mode, target, desired = self._choose_goal(obs, c, x, hp, farming,
                                                  on_own_base)

        best, best_score = (0, 0), None
        for d in range(9):
            dx, dy = DIRS[d]
            nx, ny = c + dx, c + dy
            if d and self._blocked(obs, nx, ny, v):
                continue
            score = self._position_score(mode, target, desired, dx, dy)
            if obs[B_THEIRS, ny, nx] > 0:
                score += 50.0                  # base inimiga fere 2 por passo
            if obs[BULLET_ENEMY, ny, nx] > 0:
                score += 2.0
            shot_dir, shot_score = self._best_shot(obs, nx, ny, v, reach,
                                                   farming)
            score -= 0.6 * shot_score
            score += self.noise * float(self.rng.random())
            if best_score is None or score < best_score:
                best, best_score = (d, shot_dir), score
        return best[0] * 9 + best[1]

    # ------------------------------------------------------------------ #
    # Objetivo
    # ------------------------------------------------------------------ #
    def _choose_goal(self, obs, c, x, hp, farming, on_own_base):
        """(modo, alvo relativo (tx, ty), distância desejada)."""
        v = obs.shape[1]
        # 1) Pouca vida: volta para a base (oeste, no referencial canônico).
        if hp < RETREAT_HP:
            return "go", (1.0 - x, 0.0), 0
        if on_own_base and hp < HEALED_HP:
            return "hold", (0, 0), 0

        # 2) Inimigo ou invasor perto: briga.
        enemy = self._nearest(obs, ENEMY, c, v, 6)
        if enemy is not None:
            return "align", enemy, 4
        invader = self._nearest(obs, INVADER, c, v, 4)
        if invader is not None:
            return "align", invader, 3

        # 3) Torres que não são nossas.
        if not farming:
            goal = self._nearest_tower(obs, c, own=False)
            if goal is None:                    # temos as 3: segura o meio
                goal = self._tower_rel(obs, 1)
                return "go", goal, 0
            near = max(abs(goal[0]), abs(goal[1])) - 0.5
            if near > 6:
                return "go", goal, 0
            return "align", goal, 3

        # 4) Farm: forma comum mais próxima.
        shape = self._nearest(obs, SHAPE, c, v, c)
        if shape is not None:
            return "align", shape, 2
        return "go", self._tower_rel(obs, 1), 0

    # ------------------------------------------------------------------ #
    def _tower_rel(self, obs, k):
        c = obs.shape[1] // 2
        return (float(obs[S_TOWER + 2 * k, c, c]) * W,
                float(obs[S_TOWER + 2 * k + 1, c, c]) * H)

    def _nearest_tower(self, obs, c, own):
        best, best_d = None, 1e9
        for k in range(3):
            owner = float(obs[S_OWNER + k, c, c])
            if not own and owner > 0:       # já é nossa: ignora
                continue
            rel = self._tower_rel(obs, k)
            d = max(abs(rel[0]), abs(rel[1]))
            if d < best_d:
                best, best_d = rel, d
        return best

    @staticmethod
    def _nearest(obs, channel, c, v, radius):
        best, best_d = None, radius + 1
        ys, xs = np.nonzero(obs[channel] > 0)
        for yy, xx in zip(ys, xs):
            if (xx, yy) == (c, c):
                continue
            dx, dy = int(xx - c), int(yy - c)
            d = max(abs(dx), abs(dy)) + 0.01 * math.hypot(dx, dy)
            if d < best_d:
                best, best_d = (dx, dy), d
        return best

    # ------------------------------------------------------------------ #
    # Movimento e tiro
    # ------------------------------------------------------------------ #
    @staticmethod
    def _blocked(obs, x, y, v) -> bool:
        if not (0 <= x < v and 0 <= y < v):
            return True
        return bool(obs[WALL, y, x] > 0 or obs[SHAPE, y, x] > 0
                    or obs[INVADER, y, x] > 0 or obs[ALLY, y, x] > 0
                    or obs[ENEMY, y, x] > 0 or obs[T_OURS, y, x] > 0
                    or obs[T_THEIRS, y, x] > 0 or obs[T_NEUTRAL, y, x] > 0)

    @staticmethod
    def _position_score(mode, target, desired, dx, dy) -> float:
        if mode == "hold":
            return 0.0 if (dx, dy) == (0, 0) else 1.0
        rx, ry = target[0] - dx, target[1] - dy
        dist = max(abs(rx), abs(ry))
        if mode == "go":
            return dist + 0.01 * math.hypot(rx, ry)
        # "align": mantém a distância e procura uma das 8 linhas de tiro
        return 3 * _misalign(int(round(rx)), int(round(ry))) \
            + abs(dist - desired) + 0.01 * math.hypot(rx, ry)

    @staticmethod
    def _best_shot(obs, cx, cy, v, reach, farming):
        """Melhor direção de tiro a partir da casa (cx, cy) e sua nota."""
        best_dir, best = 0, 0.0
        for d in range(1, 9):
            dx, dy = DIRS[d]
            x, y = cx, cy
            for i in range(1, reach + 1):
                x, y = x + dx, y + dy
                if not (0 <= x < v and 0 <= y < v) or obs[WALL, y, x] > 0:
                    break
                if obs[T_OURS, y, x] > 0:
                    continue                    # a bala atravessa
                score = 0.0
                if obs[T_THEIRS, y, x] > 0 or obs[T_NEUTRAL, y, x] > 0:
                    score = 2.0 if farming else 5.0
                elif obs[INVADER, y, x] > 0:
                    score = 6.0 if i > 2 else 3.0
                elif obs[SHAPE, y, x] > 0:
                    k = float(obs[SHAPE, y, x])     # .33 / .66 / 1
                    score = (1.0 + 3.0 * k) if farming else 0.5
                elif obs[ENEMY, y, x] > 0:
                    score = 6.0 + (4.0 if obs[ENEMY, y, x] <= 0.3 else 0.0)
                elif obs[ALLY, y, x] > 0:
                    continue                    # a bala atravessa aliados
                else:
                    continue
                score /= 1.0 + 0.1 * i
                if score > best:
                    best_dir, best = d, score
                break
        return best_dir, best
