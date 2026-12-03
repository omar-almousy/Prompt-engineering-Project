# Install required libraries
#!pip install git+https://github.com/ibm-granite-community/utils \   "langchain_community<0.3.0" \replicate

import os
from openai import OpenAI
from google.colab import userdata
import ipywidgets as widgets
from IPython.display import display, Markdown, HTML

os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY").strip()
print("OPENROUTER_API_KEY loaded from Google Colab secret.")

MODEL_NAME = "qwen/qwen3.8-27b:free"
MAX_TOKENS = 1024
TEMPERATURE = 0.2

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

class OpenRouterLLM:
    def invoke(self, prompt):
        r = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            extra_body={"reasoning": {"enabled": False}},
        )
        choice = r.choices[0]
        return choice.message.content or f"(empty response, finish_reason: {choice.finish_reason})"

llm = OpenRouterLLM()
print(f"✅ Model initialized: {MODEL_NAME}")

# Input To Project: Bulleted, messy, partial notes
input = """Project: Alpha CRM Upgrade — Weekly Update Notes
• Login issue fixed for 80% users, pending bug #3421
• Deployment for Phase 2 pushed from 15th to 19th
• Client appreciated responsiveness
• Risk: insufficient test data for UAT
• Next steps: Dev team to finalize API changes, Testing team to complete regression
• Need to highlight dependency on Data Engineering
"""


print("Sample inputs loaded successfully!")
print("\nYou will use 'input' as the Project Updates in the exercises below.")

# Direct, zero-shot prompt
zero_shot_prompt = "Write a 120-word weekly project update."

print("🔵 TASK 2: Zero-Shot Prompting")
print("="*60)
print(f"Prompt: {zero_shot_prompt}\n")

# Get response from model
zero_shot_response = llm.invoke(zero_shot_prompt)

print("Response:")
print("-"*60)
print(zero_shot_response)
print("-"*60)

# Task-specific prompt with structure
def create_structured_prompt(project_input):
    prompt = f"""Create a 120-word weekly project update for internal stakeholders.
Include: current status, completed tasks, risks, and next steps.

Based on this input:
{project_input}
"""
    return prompt

# Let's use Input A for this task
structured_prompt = create_structured_prompt(input)

print("🟢 TASK 3: Task-Specific Prompt with Structured Instructions")
print("="*60)
print("Prompt:")
print(structured_prompt)
print("\nGenerating response...\n")

# Get response from model
structured_response = llm.invoke(structured_prompt)

print("Response:")
print("-"*60)
print(structured_response)
print("-"*60)

# Advanced prompt with role, tone, and format
def create_advanced_prompt(project_input):
    prompt = f"""You are a project reporting assistant for an IT services company.

Task: Generate a 120-word weekly project update for internal stakeholders.

Tone: Concise and professional.

Format: Use bullet points for the following sections:
- Current Status
- Completed Tasks
- Risks/Issues
- Next Steps

Input information:
{project_input}

Generate the update now:
"""
    return prompt

# Test with Project Input
advanced_prompt = create_advanced_prompt(input)

print("🟣 TASK 4: Advanced Prompt Engineering")
print("="*60)
print("Prompt:")
print(advanced_prompt)
print("\nGenerating response...\n")

# Get response from model
advanced_response = llm.invoke(advanced_prompt)

print("Response:")
print("-"*60)
print(advanced_response)
print("-"*60)