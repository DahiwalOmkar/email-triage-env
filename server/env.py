from __future__ import annotations
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
import random
import uuid

from openenv.core.env_server import Environment
from openenv.core.env_server.types import State
from email_triage_env.models import EmailTriageAction, EmailTriageObservation

# ====================== REWARD MODEL ======================
class Reward(BaseModel):
    value: float = Field(..., ge=-1.0, le=1.0)

# ====================== EMAIL DATA ======================
SAMPLE_EMAILS = [
    {"id": 1, "task": "easy_classify", "subject": "Win ₹10,000 cashback on UPI payment!", "body": "Claim now before offer ends.", "sender": "offers@paytm.com", "ground_truth": {"classification": "promotional", "action": "archive"}},
    {"id": 2, "task": "easy_classify", "subject": "Team sync call at 3 PM today", "body": "Please join the meeting.", "sender": "manager@company.in", "ground_truth": {"classification": "work", "action": "reply"}},
    {"id": 3, "task": "medium_action", "subject": "Your electricity bill is due", "body": "Pay before 10th April.", "sender": "bills@mseb.gov.in", "ground_truth": {"classification": "work", "action": "reply"}},
    {"id": 4, "task": "hard_reply", "subject": "Follow-up on your job application", "body": "We loved your resume. When are you free for interview?", "sender": "hr@startup.in", "ground_truth": {"classification": "work", "action": "reply", "reply_quality": "high"}},
]
SESSION_STATES: Dict[str, Dict[str, Any]] = {}
# ====================== ENVIRONMENT ======================
class EmailTriageEnv(Environment[EmailTriageAction, EmailTriageObservation, State]):

    def __init__(self):
        super().__init__()
        self.current_email = None
        self.inbox_summary = "No previous actions."
        self.done = False
        self.current_task = None
        self.cumulative_reward = 0.0
        self.step_count = 0
        self.history = []

    # ✅ CORRECT RESET
    def reset(
        self,
        task_id: Optional[str] = None,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        session_id: Optional[str] = None,
        **kwargs: Any,
    ) -> EmailTriageObservation:

        session_id = session_id or str(uuid.uuid4())
        self.session_id = session_id
        self.step_count = 0
        self.done = False
        self.cumulative_reward = 0.0
        self.history = []

        self.current_task = task_id or random.choice(
            ["easy_classify", "medium_action", "hard_reply"]
        )

        possible = [e for e in SAMPLE_EMAILS if e["task"] == self.current_task]
        self.current_email = random.choice(possible)

        self.inbox_summary = "New email received."

        SESSION_STATES[session_id] = {
            "current_email": self.current_email,
            "inbox_summary": self.inbox_summary,
            "done": self.done,
            "current_task": self.current_task,
            "cumulative_reward": self.cumulative_reward,
            "step_count": self.step_count,
            "history": self.history,
        }

        return EmailTriageObservation(
            current_email=self.current_email,
            inbox_summary=self.inbox_summary,
            available_actions=["classify", "reply", "archive", "forward", "snooze", "delete"],
        )

    # ✅ FIXED STEP (VERY IMPORTANT)
    def step(
        self,
        action: EmailTriageAction,
        timeout_s: Optional[float] = None,
        session_id: Optional[str] = None,
        **kwargs: Any,
    ) -> EmailTriageObservation:

        session_id = session_id or getattr(self, "session_id", None)
        if session_id is None or session_id not in SESSION_STATES:
            raise ValueError("Call reset() before step() with a valid session_id")

        state = SESSION_STATES[session_id]
        self.current_email = state["current_email"]
        self.current_task = state["current_task"]
        self.inbox_summary = state["inbox_summary"]
        self.done = state["done"]
        self.cumulative_reward = state["cumulative_reward"]
        self.step_count = state["step_count"]
        self.history = state["history"]

        self.step_count += 1
        self.history.append(action.model_dump())

        reward_value = self._compute_dense_reward(action)
        self.cumulative_reward += reward_value
        self.done = self.step_count >= 3

        grader_score = self._get_grader_score(action)

        self.inbox_summary = f"Last actions: {self.history[-3:]}"

        SESSION_STATES[session_id] = {
            "current_email": self.current_email,
            "inbox_summary": self.inbox_summary,
            "done": self.done,
            "current_task": self.current_task,
            "cumulative_reward": self.cumulative_reward,
            "step_count": self.step_count,
            "history": self.history,
        }

        observation = EmailTriageObservation(
            current_email=self.current_email,
            inbox_summary=self.inbox_summary,
            available_actions=["classify", "reply", "archive", "forward", "snooze", "delete"],
            reward=round(reward_value, 3),
            done=self.done,
            grader_score=grader_score,
            step_count=self.step_count,
        )

        return observation

    # ====================== REWARD ======================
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

    # ====================== GRADER ======================
    def _get_grader_score(self, action: EmailTriageAction) -> float:
        if self.current_email is None:
            return 0.0

        gt = self.current_email["ground_truth"]

        if self.current_task == "easy_classify":
            return 1.0 if action.classification == gt.get("classification") else 0.0

        elif self.current_task == "medium_action":
            return 1.0 if (
                action.classification == gt.get("classification")
                and action.action_type == gt.get("action")
            ) else 0.5

        elif self.current_task == "hard_reply":
            if action.action_type == "reply" and action.reply_draft and len(action.reply_draft) > 20:
                return 1.0
            elif action.action_type == "reply":
                return 0.7
            else:
                return 0.0

        return 0.0

    # ====================== STATE ======================
    @property
    def state(self) -> State:
        return State(
            episode_id=self.current_task,
            step_count=self.step_count,
        )

    def close(self) -> None:
        return None


# ====================== TASKS ======================
def get_tasks():
    return [
        {"id": "easy_classify", "name": "Easy - Email Classification"},
        {"id": "medium_action", "name": "Medium - Action Decision"},
        {"id": "hard_reply", "name": "Hard - Reply Generation"},
    ]