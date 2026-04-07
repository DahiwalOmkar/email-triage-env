---
title: Email Triage Env
emoji: 📧
colorFrom: blue
colorTo: green
sdk: docker
---

# Email Triage Environment - OpenEnv

A real-world email triage and smart reply environment for RL agents. Built for Meta PyTorch OpenEnv Hackathon x Scaler School of Technology.

## Environment Description
This environment simulates a professional inbox where an AI agent must:
- Classify incoming emails
- Decide the correct action (reply, archive, delete, etc.)
- Draft context-aware replies when needed

It represents a genuine productivity task that companies like Meta would use for post-training RL agents.

## Tasks (3 tasks with difficulty progression)
1. **Easy** - Email Classification (spam / important / promotional / personal / work)
2. **Medium** - Decide correct action + classification
3. **Hard** - Smart reply drafting with meaningful content

## Reward Function
Dense reward with partial progress:
- +0.4 for correct classification
- +0.3 for correct action
- +0.2 for attempting a reply
- Penalties for destructive actions (e.g., deleting important emails)

## Baseline Scores
Average Grader Score: **0.833**

## Setup
```bash
uv sync
uv run server

Deployment

Deployed as Hugging Face Space (OpenEnv compliant).

Author

Omkar Dahiwal