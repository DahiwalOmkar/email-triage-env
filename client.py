# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Email Triage Env Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import EmailTriageAction, EmailTriageObservation


class EmailTriageEnv(
    EnvClient[EmailTriageAction, EmailTriageObservation, State]
):
    """
    Client for the Email Triage Environment.
    """

    def _step_payload(self, action: EmailTriageAction) -> Dict:
        """
        Convert action to JSON payload for step message.
        """
        return {
            "action_type": action.action_type,
            "classification": action.classification,
            "reply_draft": action.reply_draft,
        }

    def _parse_result(self, payload: Dict) -> StepResult[EmailTriageObservation]:
        """
        Parse server response into StepResult[EmailTriageObservation].
        """
        obs_data = payload.get("observation", {})

        observation = EmailTriageObservation(
            current_email=obs_data.get("current_email", {}),
            inbox_summary=obs_data.get("inbox_summary", ""),
            available_actions=obs_data.get("available_actions", []),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )