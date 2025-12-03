import subprocess
import tempfile
import json
from duckduckgo_search import DDGS
from transformers import pipeline

llm = pipeline("text-generation", model="gpt2")

def call_llm(prompt, max_tokens=300):
    response = llm(prompt, max_length=max_tokens, do_sample=True)
    return response[0]["generated_text"]

def web_search(query):
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=5)
        return [r["body"] for r in results]

def execute_python(code):
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tmp:
        tmp.write(code.encode())
        tmp.flush()
        try:
            output = subprocess.check_output(["python3", tmp.name], stderr=subprocess.STDOUT)
            return output.decode()
        except subprocess.CalledProcessError as e:
            return e.output.decode()

class AutoPilotGPT:
    def __init__(self):
        self.memory = []

    def think(self, goal):
        prompt = f"""You are an autonomous AI agent.

Goal: {goal}

Memory: {self.memory}

Decide the next best action:
- SEARCH[query]
- WRITE_CODE[code]
- RUN_CODE
- RESPOND[result]

Return JSON only:
{{"action": "...", "content": "..."}}"""
        response = call_llm(prompt)
        try:
            return json.loads(response[response.index("{"):response.rindex("}")+1])
        except:
            return {"action": "RESPOND", "content": "LLM parsing error."}

    def act(self, instruction):
        action = instruction["action"]
        content = instruction["content"]

        if action == "SEARCH":
            result = web_search(content)
            self.memory.append({"search": result})
            return result

        elif action == "WRITE_CODE":
            self.last_code = content
            return "Code written."

        elif action == "RUN_CODE":
            result = execute_python(self.last_code)
            self.memory.append({"execution": result})
            return result

        else:
            return content

def run_agent(goal, steps=5):
    agent = AutoPilotGPT()
    for _ in range(steps):
        decision = agent.think(goal)
        output = agent.act(decision)
        print(">>>", decision["action"], "\n", output, "\n")
