import ollama
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

class ChatMemory:
    """Manages short-term memory (chat history) for sessions."""
    def __init__(self):
        self.sessions = {}

    def get_history(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return self.sessions[session_id]

    def add_message(self, session_id, role, content):
        history = self.get_history(session_id)
        history.append({"role": role, "content": content})

    def clear(self, session_id):
        if session_id in self.sessions:
            self.sessions[session_id] = []

class RetrievalManager:
    """Handles dataset loading, embedding, and similarity search."""
    def __init__(self, dataset_name="Muennighoff/mbpp", model_name="all-MiniLM-L6-v2"):
        print(f"Loading dataset {dataset_name}...")
        self.dataset = load_dataset(dataset_name, "full")
        self.test_ds = self.dataset["test"].select(range(200))
        
        print(f"Loading embedder {model_name}...")
        self.embedder = SentenceTransformer(model_name)
        
        print("Precomputing embeddings...")
        self.problem_texts = [x["text"] for x in self.test_ds]
        self.problem_embeddings = self.embedder.encode(self.problem_texts)

    def retrieve_similar(self, query, k=3):
        query_emb = self.embedder.encode([query])
        scores = np.dot(self.problem_embeddings, query_emb.T).flatten()
        top_k_indices = np.argsort(scores)[-k:][::-1]
        return [self.test_ds[int(i)] for i in top_k_indices]

import sys
import io
import traceback

class Tool:
    """Base class for tools that the agent can use."""
    def __init__(self, name, description):
        self.name = name
        self.description = description

    def execute(self, *args, **kwargs):
        raise NotImplementedError

class PythonExecutor(Tool):
    """Executes Python code and returns the stdout/stderr."""
    def __init__(self):
        super().__init__(
            name="python_executor",
            description="Executes Python code. Input should be a valid Python code string. Returns output or error."
        )

    def execute(self, code):
        # Redirect stdout and stderr to capture them
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        redirected_output = io.StringIO()
        redirected_error = io.StringIO()
        sys.stdout = redirected_output
        sys.stderr = redirected_error
        
        try:
            # We use a shared globals dict for the execution
            exec(code, {})
            result = redirected_output.getvalue()
            error = redirected_error.getvalue()
        except Exception:
            result = redirected_output.getvalue()
            error = traceback.format_exc()
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        
        if error:
            return f"Error encountered:\n{error}"
        return result if result.strip() else "Code executed successfully (no output)."

class CodingTutorAgent:
    """Orchestrates memory, retrieval, and LLM interaction with Tool support."""
    def __init__(self, model="llama2", system_prompt=None):
        self.model = model
        self.memory = ChatMemory()
        self.retriever = RetrievalManager()
        self.tools = {"python_executor": PythonExecutor()}
        
        self.system_prompt = system_prompt or (
            "You are an expert Python coding tutor. "
            "Explain concepts clearly, provide hints, and guide the learner step-by-step.\n\n"
            "TOOLS:\n"
            "You have access to the following tools:\n"
            "- python_executor: Executes Python code. Usage: TOOL: python_executor(code=\"your code here\")\n\n"
            "If you need to verify code or run something, use the tool. "
            "After using a tool, you will receive the output. Then continue your response."
        )

    def chat(self, user_input, session_id="default"):
        history = self.memory.get_history(session_id)
        
        context = ""
        if len(history) < 2:
            similar_problems = self.retriever.retrieve_similar(user_input)
            context = "\nReference Examples:\n"
            for ex in similar_problems:
                context += f"\nProblem: {ex['text']}\nSolution: {ex['code']}\n"

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        
        messages.extend(history)
        
        full_prompt = user_input
        if context:
            full_prompt = f"Context: {context}\n\nUser Question: {user_input}"
        
        messages.append({"role": "user", "content": full_prompt})

        # --- Tool Execution Loop ---
        # Note: Llama2/Mistral might not support native tool calling, 
        # so we implement a simple string-based 'ReAct' pattern parser.
        
        response = ollama.chat(model=self.model, messages=messages)
        reply = response["message"]["content"]

        # Check for tool call: TOOL: tool_name(arg="value")
        if "TOOL:" in reply:
            try:
                # Basic parsing: TOOL: python_executor(code="...")
                tool_part = reply.split("TOOL:")[1].strip()
                tool_name = tool_part.split("(")[0]
                code_param = tool_part.split('code="')[1].rsplit('"', 1)[0]
                
                if tool_name in self.tools:
                    print(f"--- Agent calling tool: {tool_name} ---")
                    tool_output = self.tools[tool_name].execute(code_param)
                    
                    # Feed tool output back to LLM
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "user", "content": f"TOOL_OUTPUT: {tool_output}"})
                    
                    final_response = ollama.chat(model=self.model, messages=messages)
                    reply = final_response["message"]["content"]
            except Exception as e:
                reply += f"\n\n(Error parsing tool call: {str(e)})"

        self.memory.add_message(session_id, "user", user_input)
        self.memory.add_message(session_id, "assistant", reply)

        return reply
