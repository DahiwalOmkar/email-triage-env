from __future__ import annotations
from typing import Dict, Any, List, Optional, Literal, Tuple
from pydantic import BaseModel, Field
import random

from openenv.core.env_server import Environment
from openenv.core.env_server.types import State
from email_triage_env.models import EmailTriageAction, EmailTriageObservation

class Reward(BaseModel):
    value: float = Field(..., ge=-1.0, le=1.0)

# ====================== EMAIL DATA ======================
SAMPLE_EMAILS = [
    {"id": 1, "task": "easy_classify", "subject": "Win ₹10,000 cashback on UPI payment!", "body": "Claim now before offer ends.", "sender": "offers@paytm.com", "ground_truth": {"classification": "promotional", "action": "archive"}},
    {"id": 2, "task": "easy_classify", "subject": "Team sync call at 3 PM today", "body": "Please join the meeting.", "sender": "manager@company.in", "ground_truth": {"classification": "work", "action": "reply"}},
    {"id": 3, "task": "medium_action", "subject": "Your electricity bill is due", "body": "Pay before 10th April.", "sender": "bills@mseb.gov.in", "ground_truth": {"classification": "work", "action": "reply"}},
    {"id": 4, "task": "hard_reply", "subject": "Follow-up on your job application", "body": "We loved your resume. When are you free for interview?", "sender": "hr@startup.in", "ground_truth": {"classification": "work", "action": "reply", "reply_quality": "high"}},
]

# ====================== ENVIRONMENT IMPLEMENTATION ======================
class EmailTriageEnv(Environment[EmailTriageAction, EmailTriageObservation, State]):
    def __init__(self):
        super().__init__()
        self.current_email: Optional[Dict[str, Any]] = None
        self.inbox_summary: str = "No previous actions."
        self.done: bool = False
        self.current_task: Optional[str] = None
        self.cumulative_reward: float = 0.0
        self.step_count: int = 0
        self.history: List[Dict[str, Any]] = []

    def reset(
        self,
        task_id: Optional[str] = None,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> EmailTriageObservation:
        self.step_count = 0
        self.done = False
        self.cumulative_reward = 0.0
        self.history = []
        self.current_task = task_id or random.choice(["easy_classify", "medium_action", "hard_reply"])
        
        possible = [e for e in SAMPLE_EMAILS if e["task"] == self.current_task]
        self.current_email = random.choice(possible) if possible else SAMPLE_EMAILS[0]
        
        self.inbox_summary = "New email received."
        return EmailTriageObservation(current_email=self.current_email, inbox_summary=self.inbox_summary)

    def step(
        self,
        action: EmailTriageAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> EmailTriageObservation:
        if self.current_email is None:
            raise ValueError("Call reset() before step()")

        self.step_count += 1
        self.history.append(action.model_dump())

        reward_value = self._compute_dense_reward(action)
        self.cumulative_reward += reward_value
        self.done = self.step_count >= 3

        self.inbox_summary = f"Recent actions: {len(self.history)} | Last: {action.action_type}"

        observation = EmailTriageObservation(
            current_email=self.current_email,
            inbox_summary=self.inbox_summary,
            available_actions=["classify", "reply", "archive", "forward", "snooze", "delete"],
            reward=round(reward_value, 3),
            done=self.done,
            metadata={
                "task": self.current_task,
                "step_count": self.step_count,
                "cumulative_reward": self.cumulative_reward,
                "grader_score": self._get_grader_score(action),
            },
        )

        return observation

    def _compute_dense_reward(self, action: EmailTriageAction) -> float:
        if self.current_email is None:
            return 0.0
        gt = self.current_email["ground_truth"]
        reward = 0.0

        if action.classification == gt.get("classification"):
            reward += 0.45
        if action.action_type == gt.get("action"):
            reward += 0.35
        if action.action_type == "reply" and action.reply_draft and len(action.reply_draft) > 10:
            reward += 0.25

        if action.action_type == "delete" and gt.get("classification") in ["important", "work"]:
            reward -= 0.6
        if action.action_type == "archive" and gt.get("action") == "reply":
            reward -= 0.25

        return max(-1.0, min(1.0, reward))

    def _get_grader_score(self, action: EmailTriageAction) -> float:
        if self.current_email is None:
            return 0.0
        gt = self.current_email["ground_truth"]
        score = 0.0

        if self.current_task == "easy_classify":
            score = 1.0 if action.classification == gt.get("classification") else 0.0
        elif self.current_task == "medium_action":
            score = 1.0 if (action.classification == gt.get("classification") and action.action_type == gt.get("action")) else 0.5
        elif self.current_task == "hard_reply":
            if action.action_type == "reply" and action.reply_draft and len(action.reply_draft) > 20:
                score = 1.0
            elif action.action_type == "reply":
                score = 0.7
            else:
                score = 0.0
        return score

    @property
    def state(self) -> State:
        return State(
            episode_id=self.current_task,
            step_count=self.step_count,
            current_email_id=self.current_email["id"] if self.current_email else None,
            task=self.current_task,
            inbox_summary=self.inbox_summary,
            done=self.done,
            cumulative_reward=self.cumulative_reward,
        )

    def close(self) -> None:
        """Close the environment resources if needed."""
        return None


def get_tasks() -> List[Dict[str, Any]]:
    return [
        {"id": "easy_classify", "name": "Easy - Email Classification", "difficulty": "easy"},
        {"id": "medium_action", "name": "Medium - Decide Correct Action", "difficulty": "medium"},
        {"id": "hard_reply", "name": "Hard - Smart Reply Drafting", "difficulty": "hard"}
    ]

if __name__ == "__main__":
    print("✅ Email Triage Environment loaded successfully!")