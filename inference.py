"""
MANDATORY Baseline Inference Script for OpenEnv Hackathon
"""

import os
import sys
import importlib.util

# BULLETPROOF DYNAMIC IMPORT (fixes all import errors)
spec = importlib.util.spec_from_file_location("env", "env.py")
if spec is None or spec.loader is None:
    raise ImportError("Could not load env.py")
env_module = importlib.util.module_from_spec(spec)
sys.modules["env"] = env_module
spec.loader.exec_module(env_module)

EmailTriageEnv = env_module.EmailTriageEnv
get_tasks = env_module.get_tasks

from openai import OpenAI

# === REQUIRED ENVIRONMENT VARIABLES ===
# === REQUIRED ENVIRONMENT VARIABLES ===
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")  #  NO DEFAULT

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN
)

def run_inference(env_instance, task_id: str):
    print(f"START task={task_id}")
    
    obs = env_instance.reset(task_id=task_id)
    total_reward = 0.0
    steps_taken = 0
    info = {"grader_score": 0.0}

    for step in range(5):
        prompt = f"""You are an intelligent email triage assistant.

Current email:
Subject: {obs.current_email.get('subject', '')}
From: {obs.current_email.get('sender', '')}
Body: {obs.current_email.get('body', '')}

Inbox summary: {obs.inbox_summary}

Reply with valid JSON only:
{{
  "action_type": "classify" or "reply" or "archive" or "forward" or "snooze" or "delete",
  "classification": "spam" or "important" or "promotional" or "personal" or "work",
  "reply_draft": "your short reply here if replying"
}}
"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=300,
            response_format={"type": "json_object"}
        )

        try:
            action_dict = eval(response.choices[0].message.content)
        except:
            action_dict = {"action_type": "archive", "classification": "promotional"}

        obs, reward, done, info = env_instance.step(action_dict)
        total_reward += reward.value
        steps_taken = step + 1

        print(f"STEP action={action_dict}")

        if done:
            break

    print(f"END score={info.get('grader_score', 0.0)} reward={total_reward}")

    return {
        "task": task_id,
        "final_reward": total_reward,
        "grader_score": info.get("grader_score", 0.0),
        "steps": steps_taken
    }

def main():
    env_instance = EmailTriageEnv()
    tasks = get_tasks()
    
    print("Running Email Triage Baseline Inference...")
    results = []
    
    for task in tasks:
        print(f"Testing task: {task['name']}")
        result = run_inference(env_instance, task["id"])
        results.append(result)
        print(f"  -> Grader Score: {result['grader_score']:.2f} | Reward: {result['final_reward']:.2f}")
    
    avg_score = sum(r["grader_score"] for r in results) / len(results)
    print(f"\nBaseline completed! Average Grader Score: {avg_score:.3f}")
    print("This script satisfies the mandatory baseline requirement.")

if __name__ == "__main__":
    main()