# AI Coding Tutor Agent

A modular, context-aware Python coding tutor built with a Retrieval-Augmented Generation (RAG) system, short-term memory, and an integrated Python code execution tool.

## 🚀 Features

- **Short-Term Memory**: Remembers previous turns in a conversation, allowing for natural follow-up questions.
- **RAG (Retrieval-Augmented Generation)**: Uses the MBPP (Mostly Basic Python Problems) dataset to retrieve relevant code examples and concepts to provide more accurate tutoring.
- **Python Executor Tool**: The agent can verify the code it generates by executing it in a sandbox and analyzing the output/errors.
- **Modular Architecture**: Cleanly separated logic for memory, retrieval, and tool execution.

## 🛠️ Tech Stack

- **LLM**: [Ollama](https://ollama.ai/) (default: `llama2`)
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Dataset**: `Muennighoff/mbpp` via Hugging Face `datasets`
- **Core Logic**: Python 3.11+

## 📦 Installation

1. **Install Ollama**:
   Ensure you have Ollama installed and the model downloaded:
   ```bash
   ollama pull llama2
   ```

2. **Install Python Dependencies**:
   ```bash
   pip install ollama datasets sentence-transformers numpy
   ```

## 📂 Project Structure

- `agent_core.py`: The heart of the project. Contains:
  - `ChatMemory`: Manages session history.
  - `RetrievalManager`: Handles RAG logic and dataset search.
  - `PythonExecutor`: A tool to safely run code and capture output.
  - `CodingTutorAgent`: The orchestrator class.
- `agents.ipynb`: Interactive demonstration notebook with test cases for memory and tool usage.

## 🚀 Usage

Open `agents.ipynb` in your favorite editor (VS Code, Jupyter) and run the cells.

### Example Interaction:

1. **Ask for a concept**: "I want to learn about binary search."
2. **Follow up**: "Can you give me a harder practice question?" (The agent remembers you're talking about binary search).
3. **Verify result**: "Can you verify if this code works for list `[1, 2, 3]` and target `2`?"
   - The agent will use the `python_executor` tool, run the code, and report: "Code executed successfully. Result: index 1."

## 🔧 Extending the Agent

To add new tools, simply subclass the `Tool` class in `agent_core.py` and register it in the `CodingTutorAgent.__init__` method.
