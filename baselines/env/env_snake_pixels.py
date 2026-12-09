from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SnakePixelEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    DISTANCE_REWARD = 0.5

    EMPTY_COLOR = np.array([25, 29, 35], dtype=np.uint8)
    GRID_COLOR = np.array([57, 65, 75], dtype=np.uint8)
    BODY_COLOR = np.array([49, 184, 91], dtype=np.uint8)
    HEAD_COLOR = np.array([255, 213, 74], dtype=np.uint8)
    APPLE_COLOR = np.array([231, 65, 65], dtype=np.uint8)
    DIRECTION_COLOR = np.array([68, 47, 17], dtype=np.uint8)
    BORDER_COLOR = np.array([176, 185, 196], dtype=np.uint8)

    _UP_ARROW = np.array(
        [
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
        ],
        dtype=bool,
    )

    _MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))

    def __init__(
        self,
        grid_size: int = 10,
        cell_size: int = 20,
        render_mode: str | None = "rgb_array",
    ) -> None:
        super().__init__()

        if not isinstance(grid_size, int) or isinstance(grid_size, bool):
            raise TypeError("grid_size must be an integer")
        if grid_size < 5:
            raise ValueError(
                "grid_size must be at least 5 for the initial three-cell snake"
            )

        if not isinstance(cell_size, int) or isinstance(cell_size, bool):
            raise TypeError("cell_size must be an integer")
        if cell_size < 8:
            raise ValueError("cell_size must be at least 8 pixels")

        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")

        self.grid_size = grid_size
        self.cell_size = cell_size
        self.render_mode = render_mode

        image_size = self.grid_size * self.cell_size

        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(image_size, image_size, 3),
            dtype=np.uint8,
        )

        self.snake: list[list[int]] = []
        self.direction = 0
        self.apple: list[int] = [0, 0]
        self.score = 0
        self._board_filled = False

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        mid = self.grid_size // 2
        self.snake = [[mid, mid], [mid, mid + 1], [mid, mid + 2]]
        self.direction = 0
        self.score = 0
        self._board_filled = False
        self._place_apple()

        observation = self._get_obs()
        info = {"score": self.score, "length": len(self.snake)}
        return observation, info

    def _place_apple(self) -> bool:
        occupied = {tuple(segment) for segment in self.snake}
        free_cells = [
            (x, y)
            for y in range(self.grid_size)
            for x in range(self.grid_size)
            if (x, y) not in occupied
        ]

        if not free_cells:
            self._board_filled = True
            return False

        index = int(self.np_random.integers(len(free_cells)))
        apple_x, apple_y = free_cells[index]
        self.apple = [apple_x, apple_y]
        return True

    def _draw_cell(
        self,
        image: np.ndarray,
        x: int,
        y: int,
        color: np.ndarray,
        inset: int = 2,
    ) -> None:
        x0 = x * self.cell_size
        y0 = y * self.cell_size
        x1 = x0 + self.cell_size
        y1 = y0 + self.cell_size
        image[y0 + inset : y1 - inset, x0 + inset : x1 - inset] = color

    def _draw_direction_marker(self, image: np.ndarray) -> None:
        head_x, head_y = self.snake[0]
        x0 = head_x * self.cell_size
        y0 = head_y * self.cell_size

        arrow = np.rot90(self._UP_ARROW, k=(-self.direction) % 4)
        marker_size = arrow.shape[0]
        marker_x = x0 + (self.cell_size - marker_size) // 2
        marker_y = y0 + (self.cell_size - marker_size) // 2

        marker = image[
            marker_y : marker_y + marker_size,
            marker_x : marker_x + marker_size,
        ]
        marker[arrow] = self.DIRECTION_COLOR

    def _get_obs(self) -> np.ndarray:
        image_size = self.grid_size * self.cell_size
        image = np.empty((image_size, image_size, 3), dtype=np.uint8)
        image[:] = self.GRID_COLOR

        for y in range(self.grid_size):
            for x in range(self.grid_size):
                self._draw_cell(image, x, y, self.EMPTY_COLOR, inset=1)

        for segment_x, segment_y in self.snake[1:]:
            self._draw_cell(image, segment_x, segment_y, self.BODY_COLOR, inset=3)

        head_x, head_y = self.snake[0]
        self._draw_cell(image, head_x, head_y, self.HEAD_COLOR, inset=3)
        self._draw_direction_marker(image)

        if not self._board_filled:
            apple_x, apple_y = self.apple
            self._draw_cell(
                image,
                apple_x,
                apple_y,
                self.APPLE_COLOR,
                inset=max(1, self.cell_size // 4),
            )

        border = 2
        image[:border, :, :] = self.BORDER_COLOR
        image[-border:, :, :] = self.BORDER_COLOR
        image[:, :border, :] = self.BORDER_COLOR
        image[:, -border:, :] = self.BORDER_COLOR

        return image

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}; expected 0, 1, or 2")

        if action == 0:
            self.direction = (self.direction - 1) % 4
        elif action == 1:
            self.direction = (self.direction + 1) % 4

        dx, dy = self._MOVES[self.direction]
        head_x, head_y = self.snake[0]
        new_head = [head_x + dx, head_y + dy]

        old_distance = abs(head_x - self.apple[0]) + abs(head_y - self.apple[1])

        hit_wall = (
            new_head[0] < 0
            or new_head[0] >= self.grid_size
            or new_head[1] < 0
            or new_head[1] >= self.grid_size
        )

        is_eating = new_head == self.apple

        body_to_check = self.snake if is_eating else self.snake[:-1]
        hit_self = new_head in body_to_check

        if hit_wall or hit_self:
            info = {
                "score": self.score,
                "length": len(self.snake),
                "collision": "wall" if hit_wall else "self",
                "distance_reward": 0.0,
            }

            return self._get_obs(), -3.0, True, False, info

        new_distance = abs(new_head[0] - self.apple[0]) + abs(
            new_head[1] - self.apple[1]
        )

        distance_reward = self.DISTANCE_REWARD * (old_distance - new_distance)

        self.snake.insert(0, new_head)

        if is_eating:
            reward = 25.0 + distance_reward
            self.score += 1

            apple_placed = self._place_apple()

            if not apple_placed:
                info = {
                    "score": self.score,
                    "length": len(self.snake),
                    "board_filled": True,
                    "distance_reward": distance_reward,
                }

                return self._get_obs(), reward, True, False, info

        else:
            reward = -0.1 + distance_reward
            self.snake.pop()

        info = {
            "score": self.score,
            "length": len(self.snake),
            "distance_reward": distance_reward,
        }

        return self._get_obs(), reward, False, False, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return self._get_obs()
        return None

    def close(self) -> None:
        return None
