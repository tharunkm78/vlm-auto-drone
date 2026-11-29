"""
RRT Path Planner — Standard Rapidly-exploring Random Tree + VLM-biased variant.
Operates in 2D/3D with collision checking against known obstacle maps.
"""

import math
import random
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class Node:
    """A node in the RRT tree."""

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z
        self.parent: Optional["Node"] = None
        self.cost: float = 0.0

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    def distance_to(self, other: "Node") -> float:
        return float(np.linalg.norm(self.position() - other.position()))

    def __repr__(self):
        return f"Node({self.x:.1f}, {self.y:.1f}, {self.z:.1f})"


class RRTPlanner:
    """
    RRT path planner with optional VLM bias.

    Supports both standard (blind) RRT and VLM-biased RRT where the
    VLM's suggested safe direction biases the random sampling distribution.
    """

    def __init__(
        self,
        bounds: tuple = ((-10, 10), (-10, 10), (0, 5)),
        step_size: float = 0.5,
        max_iterations: int = 1000,
        goal_threshold: float = 0.5,
        obstacle_grid: Optional[np.ndarray] = None,
    ):
        """
        Args:
            bounds: ((x_min, x_max), (y_min, y_max), (z_min, z_max)) world bounds.
            step_size: Maximum distance per RRT step.
            max_iterations: Max tree expansion iterations.
            goal_threshold: Distance to goal to consider reached.
            obstacle_grid: Optional 3D occupancy grid (1 = obstacle, 0 = free).
        """
        self.bounds = bounds
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_threshold = goal_threshold
        self.obstacle_grid = obstacle_grid
        self.nodes: list[Node] = []
        self.planning_time: float = 0.0

    def plan(
        self,
        start: tuple,
        goal: tuple,
        vlm_bias: Optional[dict] = None,
    ) -> list[tuple]:
        """
        Plan a path from start to goal.

        Args:
            start: (x, y, z) start position.
            goal: (x, y, z) goal position.
            vlm_bias: Optional dict with:
                - "direction": "left"|"right"|"forward"|"up"|"backward"
                - "weight": float 0.0–1.0 (how much to bias toward this direction)

        Returns:
            List of (x, y, z) waypoints from start to goal, or empty if no path.
        """
        import time

        t0 = time.time()

        start_node = Node(*start)
        goal_node = Node(*goal)
        self.nodes = [start_node]

        for i in range(self.max_iterations):
            # Sample a random point (with optional VLM bias)
            if vlm_bias and random.random() < vlm_bias.get("weight", 0.7):
                rand_node = self._biased_sample(start_node, goal_node, vlm_bias)
            elif random.random() < 0.1:
                # 10% goal bias for faster convergence
                rand_node = goal_node
            else:
                rand_node = self._random_sample()

            # Find nearest node in tree
            nearest = self._nearest_node(rand_node)

            # Steer toward random point
            new_node = self._steer(nearest, rand_node)

            # Check collision
            if not self._collision_free(nearest, new_node):
                continue

            new_node.parent = nearest
            new_node.cost = nearest.cost + nearest.distance_to(new_node)
            self.nodes.append(new_node)

            # Check if we reached the goal
            if new_node.distance_to(goal_node) < self.goal_threshold:
                goal_node.parent = new_node
                goal_node.cost = new_node.cost + new_node.distance_to(goal_node)
                self.nodes.append(goal_node)
                self.planning_time = time.time() - t0
                path = self._extract_path(goal_node)
                logger.info(
                    f"RRT found path: {len(path)} waypoints, "
                    f"{self.planning_time:.3f}s, {i+1} iterations"
                )
                return path

        self.planning_time = time.time() - t0
        logger.warning(
            f"RRT failed to find path after {self.max_iterations} iterations "
            f"({self.planning_time:.3f}s)"
        )
        return []

    def _random_sample(self) -> Node:
        """Sample a random point within bounds."""
        x = random.uniform(*self.bounds[0])
        y = random.uniform(*self.bounds[1])
        z = random.uniform(*self.bounds[2])
        return Node(x, y, z)

    def _biased_sample(
        self, current: Node, goal: Node, vlm_bias: dict
    ) -> Node:
        """
        Sample a point biased toward the VLM's suggested safe direction.
        """
        direction = vlm_bias.get("direction", "forward")

        # Base direction toward goal
        goal_vec = goal.position() - current.position()
        if np.linalg.norm(goal_vec) > 0:
            goal_vec = goal_vec / np.linalg.norm(goal_vec)

        # Direction offsets (in world frame — approximate)
        direction_offsets = {
            "forward": np.array([1.0, 0.0, 0.0]),
            "backward": np.array([-1.0, 0.0, 0.0]),
            "left": np.array([0.0, 1.0, 0.0]),
            "right": np.array([0.0, -1.0, 0.0]),
            "up": np.array([0.0, 0.0, 1.0]),
            "hover": np.array([0.0, 0.0, 0.0]),
        }

        bias_vec = direction_offsets.get(direction, np.array([1.0, 0.0, 0.0]))

        # Combine goal direction with bias direction
        combined = 0.4 * goal_vec + 0.6 * bias_vec
        if np.linalg.norm(combined) > 0:
            combined = combined / np.linalg.norm(combined)

        # Sample near the biased direction with some noise
        noise = np.random.normal(0, 0.3, 3)
        sample_point = current.position() + combined * self.step_size * 3 + noise

        # Clamp to bounds
        sample_point[0] = np.clip(sample_point[0], *self.bounds[0])
        sample_point[1] = np.clip(sample_point[1], *self.bounds[1])
        sample_point[2] = np.clip(sample_point[2], *self.bounds[2])

        return Node(*sample_point)

    def _nearest_node(self, target: Node) -> Node:
        """Find the nearest node in the tree to the target."""
        min_dist = float("inf")
        nearest = self.nodes[0]
        for node in self.nodes:
            d = node.distance_to(target)
            if d < min_dist:
                min_dist = d
                nearest = node
        return nearest

    def _steer(self, from_node: Node, to_node: Node) -> Node:
        """Steer from from_node toward to_node by at most step_size."""
        direction = to_node.position() - from_node.position()
        dist = np.linalg.norm(direction)
        if dist <= self.step_size:
            return Node(to_node.x, to_node.y, to_node.z)
        direction = direction / dist * self.step_size
        new_pos = from_node.position() + direction
        return Node(*new_pos)

    def _collision_free(self, from_node: Node, to_node: Node) -> bool:
        """
        Check if the path between two nodes is collision-free.
        Uses the obstacle grid if available, otherwise always returns True.
        """
        if self.obstacle_grid is None:
            return True

        # Check multiple points along the path
        steps = max(int(from_node.distance_to(to_node) / 0.1), 2)
        for i in range(steps + 1):
            t = i / steps
            pos = from_node.position() * (1 - t) + to_node.position() * t

            # Convert world coords to grid indices
            grid_shape = self.obstacle_grid.shape
            ix = int(
                (pos[0] - self.bounds[0][0])
                / (self.bounds[0][1] - self.bounds[0][0])
                * (grid_shape[0] - 1)
            )
            iy = int(
                (pos[1] - self.bounds[1][0])
                / (self.bounds[1][1] - self.bounds[1][0])
                * (grid_shape[1] - 1)
            )

            # Clamp indices
            ix = max(0, min(ix, grid_shape[0] - 1))
            iy = max(0, min(iy, grid_shape[1] - 1))

            if len(grid_shape) == 3:
                iz = int(
                    (pos[2] - self.bounds[2][0])
                    / (self.bounds[2][1] - self.bounds[2][0])
                    * (grid_shape[2] - 1)
                )
                iz = max(0, min(iz, grid_shape[2] - 1))
                if self.obstacle_grid[ix, iy, iz] == 1:
                    return False
            else:
                if self.obstacle_grid[ix, iy] == 1:
                    return False

        return True

    def _extract_path(self, goal_node: Node) -> list[tuple]:
        """Extract waypoint path from goal back to start."""
        path = []
        node = goal_node
        while node is not None:
            path.append((node.x, node.y, node.z))
            node = node.parent
        path.reverse()
        return path

    def get_stats(self) -> dict:
        """Return planning statistics."""
        return {
            "nodes_explored": len(self.nodes),
            "planning_time": round(self.planning_time, 4),
            "path_found": any(
                n.distance_to(self.nodes[-1]) < self.goal_threshold
                for n in self.nodes[-2:-1]
            )
            if len(self.nodes) > 1
            else False,
        }
