import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame

class DroneGridEnv(gym.Env):
    def __init__(self, grid_size=16, n_obstacles=4, max_steps=200):
        super().__init__()

        self.grid_size = grid_size
        self.n_obstacles = n_obstacles
        self.max_steps = max_steps

        # Actions: 0=N,1=E,2=S,3=W
        self.action_space = spaces.Discrete(4)

        # Observation: N,E,S,W, dx, dy
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(6,), dtype=np.float32
        )

        self.cell_size = 40
        self.window_size = self.grid_size * self.cell_size
        self.screen = None

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.grid = np.zeros((self.grid_size, self.grid_size))
        self.steps = 0

        self.agent_pos = np.random.randint(0, self.grid_size, size=2)

        while True:
            self.goal_pos = np.random.randint(0, self.grid_size, size=2)
            if not np.array_equal(self.goal_pos, self.agent_pos):
                break

        for _ in range(self.n_obstacles):
            while True:
                pos = np.random.randint(0, self.grid_size, size=2)
                if not np.array_equal(pos, self.agent_pos) and \
                not np.array_equal(pos, self.goal_pos):
                    self.grid[pos[0], pos[1]] = 1
                    break

        return self._get_obs(), {}

    def _get_obs(self):
        x, y = self.agent_pos

        def check(pos):
            if pos[0] < 0 or pos[0] >= self.grid_size or \
            pos[1] < 0 or pos[1] >= self.grid_size:
                return 1
            return self.grid[pos[0], pos[1]]

        N = check([x-1, y])
        E = check([x, y+1])
        S = check([x+1, y])
        W = check([x, y-1])

        # FIX 1: Use raw dx/dy normalized by grid size — preserves distance magnitude
        # so the agent can tell if it's far vs close
        dx = (self.goal_pos[0] - x) / self.grid_size
        dy = (self.goal_pos[1] - y) / self.grid_size

        return np.array([N, E, S, W, dx, dy], dtype=np.float32)

    def step(self, action):
        self.steps += 1
        x, y = self.agent_pos

        moves = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
        dx, dy = moves[action]
        new_pos = np.array([x + dx, y + dy])

        old_dist = np.linalg.norm(self.goal_pos - self.agent_pos)
        new_dist = np.linalg.norm(self.goal_pos - new_pos)

        # FIX 2: Scale progress reward relative to grid so it doesn't dwarf terminal rewards
        reward = -0.01 + (old_dist - new_dist) / self.grid_size

        terminated = False
        truncated = False
        success = 0

        if (new_pos < 0).any() or (new_pos >= self.grid_size).any():
            reward = -1.0  # FIX 3: Override, don't add — make terminal rewards absolute
            terminated = True

        elif self.grid[new_pos[0], new_pos[1]] == 1:
            reward = -1.0
            terminated = True

        elif np.array_equal(new_pos, self.goal_pos):
            reward = 1.0  # Override here too for consistency
            self.agent_pos = new_pos
            terminated = True
            success = 1

        else:
            self.agent_pos = new_pos

        if self.steps >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, {"success": success}
    
    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )

        self.screen.fill((255, 255, 255))

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                rect = pygame.Rect(
                    y * self.cell_size,
                    x * self.cell_size,
                    self.cell_size,
                    self.cell_size
                )

                if self.grid[x, y] == 1:
                    pygame.draw.rect(self.screen, (200, 0, 0), rect)

                pygame.draw.rect(self.screen, (0, 0, 0), rect, 1)

        # Draw goal
        gx, gy = self.goal_pos
        pygame.draw.rect(
            self.screen,
            (0, 200, 0),
            pygame.Rect(
                gy * self.cell_size,
                gx * self.cell_size,
                self.cell_size,
                self.cell_size
            )
        )

        # Draw agent
        ax, ay = self.agent_pos
        pygame.draw.rect(
            self.screen,
            (0, 0, 200),
            pygame.Rect(
                ay * self.cell_size,
                ax * self.cell_size,
                self.cell_size,
                self.cell_size
            )
        )

        pygame.display.flip()