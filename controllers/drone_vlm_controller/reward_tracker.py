"""
Reward Tracker — Simple reinforcement learning through reward-weighted
command learning. Tracks action outcomes and biases future decisions.
"""

import json
import time
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class RewardTracker:
    """
    Lightweight RL system that learns from action outcomes.
    
    Tracks which VLM-suggested actions succeed or fail for given
    situations and biases future decisions accordingly using
    reward-weighted preferences.
    """

    def __init__(self, config: dict = None):
        """
        Args:
            config: reward section from model_config.yaml
        """
        cfg = config or {}
        self.collision_penalty = cfg.get("collision_penalty", -10.0)
        self.progress_reward = cfg.get("progress_reward", 1.0)
        self.people_found_reward = cfg.get("people_found_reward", 50.0)
        self.mission_complete_reward = cfg.get("mission_complete_reward", 100.0)
        self.command_success_reward = cfg.get("command_success_reward", 20.0)

        # Action preference table: situation → action → cumulative reward
        self.action_prefs: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        # Action count table for averaging
        self.action_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # Episode log
        self.episode_log: list[dict] = []
        self._current_episode: list[dict] = []

    def record_action(
        self,
        situation: str,
        action: str,
        reward: float,
        metadata: dict = None,
    ):
        """
        Record an action outcome for learning.

        Args:
            situation: Categorical description of the situation
                       (e.g., "obstacle_center", "path_clear", "person_detected").
            action: The action taken (e.g., "turn_left", "proceed", "hover").
            reward: The reward received for this action.
            metadata: Optional extra info (VLM response, latency, etc.)
        """
        self.action_prefs[situation][action] += reward
        self.action_counts[situation][action] += 1

        step = {
            "timestamp": time.time(),
            "situation": situation,
            "action": action,
            "reward": reward,
            "metadata": metadata or {},
        }
        self._current_episode.append(step)

        logger.debug(
            f"Reward: situation={situation}, action={action}, "
            f"reward={reward:+.1f}"
        )

    def record_collision(self, action: str, situation: str = "collision"):
        """Record a collision event."""
        self.record_action(situation, action, self.collision_penalty)

    def record_progress(self, action: str, distance_gained: float):
        """Record forward progress toward goal."""
        reward = self.progress_reward * max(0, distance_gained)
        self.record_action("making_progress", action, reward)

    def record_people_found(self, action: str):
        """Record finding a person/survivor."""
        self.record_action("search_rescue", action, self.people_found_reward)

    def record_mission_complete(self):
        """Record successful mission completion."""
        self.record_action("mission", "complete", self.mission_complete_reward)

    def get_preferred_action(
        self, situation: str, available_actions: list[str] = None
    ) -> str | None:
        """
        Get the best action for a situation based on past rewards.

        Args:
            situation: Current situation category.
            available_actions: Optional list to restrict choices.

        Returns:
            Best action string, or None if no data.
        """
        if situation not in self.action_prefs:
            return None

        prefs = self.action_prefs[situation]
        counts = self.action_counts[situation]

        if not prefs:
            return None

        # Compute average reward per action
        avg_rewards = {}
        for action, total_reward in prefs.items():
            if available_actions and action not in available_actions:
                continue
            count = counts.get(action, 1)
            avg_rewards[action] = total_reward / count

        if not avg_rewards:
            return None

        return max(avg_rewards, key=avg_rewards.get)

    def get_action_confidence(self, situation: str, action: str) -> float:
        """
        Get confidence (0-1) in an action for a situation based on history.
        """
        if situation not in self.action_counts:
            return 0.0
        count = self.action_counts[situation].get(action, 0)
        total = sum(self.action_counts[situation].values())
        if total == 0:
            return 0.0

        avg_reward = self.action_prefs[situation].get(action, 0) / max(count, 1)
        # Normalize: positive reward → high confidence, negative → low
        confidence = 1 / (1 + np.exp(-avg_reward))  # Sigmoid
        return round(float(confidence), 3)

    def end_episode(self) -> dict:
        """
        End the current episode and return summary.
        """
        if not self._current_episode:
            return {"total_reward": 0, "steps": 0}

        total_reward = sum(s["reward"] for s in self._current_episode)
        episode_summary = {
            "steps": len(self._current_episode),
            "total_reward": round(total_reward, 2),
            "collisions": sum(
                1 for s in self._current_episode if s["reward"] < 0
            ),
            "positive_actions": sum(
                1 for s in self._current_episode if s["reward"] > 0
            ),
        }

        self.episode_log.append({
            "summary": episode_summary,
            "steps": self._current_episode.copy(),
        })
        self._current_episode = []

        logger.info(f"Episode ended: {episode_summary}")
        return episode_summary

    def save(self, filepath: str):
        """Save reward data to JSON file."""
        data = {
            "action_prefs": dict(self.action_prefs),
            "action_counts": dict(self.action_counts),
            "episodes": len(self.episode_log),
            "episode_log": self.episode_log[-10:],  # Last 10 episodes
        }
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info(f"Reward data saved to {filepath}")

    def load(self, filepath: str):
        """Load reward data from JSON file."""
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            for situation, actions in data.get("action_prefs", {}).items():
                for action, reward in actions.items():
                    self.action_prefs[situation][action] = reward
            for situation, actions in data.get("action_counts", {}).items():
                for action, count in actions.items():
                    self.action_counts[situation][action] = count
            logger.info(f"Reward data loaded from {filepath}")
        except FileNotFoundError:
            logger.info(f"No existing reward data at {filepath}")

    def get_summary(self) -> dict:
        """Get overall learning summary."""
        total_actions = sum(
            sum(counts.values()) for counts in self.action_counts.values()
        )
        total_reward = sum(
            sum(prefs.values()) for prefs in self.action_prefs.values()
        )
        return {
            "total_actions_recorded": total_actions,
            "total_cumulative_reward": round(total_reward, 2),
            "situations_learned": len(self.action_prefs),
            "episodes_completed": len(self.episode_log),
        }
