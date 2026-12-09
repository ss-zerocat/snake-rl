import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random


class SnakeEnv(gym.Env):

    def __init__(self, grid_size=10):
        super().__init__()
        self.grid_size = grid_size

        # 3 действия: 0 - поворот налево, 1 - поворот направо, 2 - ничего (продолжать прямо)
        self.action_space = spaces.Discrete(3)

        # Пространство наблюдений: матрица grid_size x grid_size, где значения от 0 до 3
        # 0: пусто, 1: тело, 2: голова, 3: яблоко
        self.observation_space = spaces.Box(
            low=0, high=3, shape=(grid_size, grid_size), dtype=np.int32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mid = self.grid_size // 2
        # Змейка: первый элемент - голова, дальше туловище
        self.snake = [[mid, mid], [mid, mid + 1], [mid, mid + 2]]
        self.direction = 0  # 0: вверх в начале

        self._place_apple()
        return self._get_obs(), {}

    def _place_apple(self):
        while True:
            self.apple = [
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1),
            ]
            if self.apple not in self.snake:
                break

    def _get_obs(self):
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        # Заполняем тело (1)
        for segment in self.snake[1:]:
            grid[segment[1], segment[0]] = 1

        # Заполняем голову (2)
        head = self.snake[0]
        grid[head[1], head[0]] = 2

        # Заполняем яблоко (3)
        grid[self.apple[1], self.apple[0]] = 3

        return grid

    def step(self, action):
        # 0: поворот налево, 1: поворот направо, 2: ничего (прямо)
        if action == 0:
            self.direction = (self.direction - 1) % 4  # налево
        elif action == 1:
            self.direction = (self.direction + 1) % 4  # направо

        # Векторы смещения: 0:вверх, 1:вправо, 2:вниз, 3:влево
        moves = [[0, -1], [1, 0], [0, 1], [-1, 0]]
        dx, dy = moves[self.direction]

        head = [self.snake[0][0] + dx, self.snake[0][1] + dy]

        terminated = False

        # Проверка на столкновение со стеной
        if (
            head[0] < 0
            or head[0] >= self.grid_size
            or head[1] < 0
            or head[1] >= self.grid_size
        ):
            terminated = True

        # Проверка на укус самого себя
        is_eating = head == self.apple
        body_to_check = self.snake if is_eating else self.snake[:-1]

        if head in body_to_check:
            terminated = True

        if terminated:
            return self._get_obs(), -20, terminated, False, {}

        # Движение вперед
        self.snake.insert(0, head)

        reward = -0.1
        if is_eating:
            reward = 10
            self._place_apple()
        else:
            self.snake.pop()

        return self._get_obs(), reward, terminated, False, {}

    def render(self):
        grid = self._get_obs()
        print("Матрица состояния:")
        print(grid)
        dir_names = ["Вверх", "Вправо", "Вниз", "Влево"]
        print(f"Текущее направление головы: {dir_names[self.direction]}")
        print("\n")


def play():
    env = SnakeEnv(grid_size=5)
    obs, info = env.reset()
    env.render()

    action_names = ["Поворот налево", "Поворот направо", "Ничего (прямо)"]
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        print(
            f"Шаг: {step+1} | Действие: {action_names[action]} | Награда: {reward} | Терминация: {terminated}"
        )
        env.render()

        if terminated:
            print("Игра окончена!")
            break


if __name__ == "__main__":
    play()
