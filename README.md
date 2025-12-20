# ETHOOS

AI agent system for mathematical reasoning using Ollama local language models.

## Setup

### Requirements
- Python 3.8+
- Ollama

### Installation

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh
ollama serve

# Pull model
ollama pull llama3.2:3b

# Setup Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install pandas requests langgraph
```

### Configuration

Edit `agent/nodes_ollama.py` line 10:
```python
MODEL_NAME = "llama3.2:3b"
```

## Usage

### Evaluation
```bash
python3 evaluate.py
```

### Prediction
```bash
python3 predict.py
```

### Interactive
```python
from agent.graph_ollama import app
result = app.invoke({'query': 'What is 7 times 8?'}, config={'recursion_limit': 50})
print(result['final_answer'])
```

## Architecture

```
agent/
├── few_shot.py         # Few-shot learning
├── graph_ollama.py     # Workflow graph
├── nodes_ollama.py     # Core reasoning
└── state.py           # State management

tools/
├── python_repl_enhanced.py  # Python execution
└── symbolic_solver.py       # Symbolic math

dataset/
├── train.csv          # Training examples
├── test.csv           # Test problems
└── output.csv         # Expected outputs
```

## Models

| Model | Accuracy | Speed | RAM |
|-------|----------|-------|-----|
| llama3.2:1b | ~40% | Fast | 2GB |
| llama3.2:3b | ~65% | Medium | 4GB |
| llama3.1:8b | ~80% | Slow | 8GB |

## Problem Types

- Spatial reasoning (room navigation, positioning)
- Optimization (shortest path, resource allocation)
- Logic puzzles (switches, riddles)  
- Arithmetic (calculations, error rates)

## License

MIT - RARES Agent for Logic Problem Solving

A multi-agent reasoning system implementing the RARES (Reasoning, Action, Reflection, Execution, Self-correction) framework for solving complex logic problems.

## Features

- **Tool-Integrated Reasoning (TIR)**: Structured approach to problem-solving with tools
- **Chain-of-Draft (CoD)**: Efficient token usage for intermediate steps
- **Rejection Sampling**: Validates tool outputs before accepting them
- **Self-Correction**: Reflection module for error recovery
- **Multiple LLM Backends**: Support for both HuggingFace API and local Ollama

## Project Structure

```
ETHOOS/
├── agent/
│   ├── state.py              # Agent state definition
│   ├── nodes.py              # Original nodes (basic version)
│   ├── nodes_enhanced.py     # Enhanced nodes with HuggingFace API
│   ├── nodes_ollama.py       # Ollama nodes for local testing
│   ├── graph.py              # Main graph (uses nodes_enhanced)
│   └── graph_ollama.py       # Ollama graph for local testing
├── tools/
│   ├── python_repl.py        # Safe Python code execution
│   └── symbolic_solver.py    # SymPy equation solver
├── dataset/
│   ├── train.csv             # Training data
│   ├── test.csv              # Test data
│   └── output.csv            # Prediction outputs
├── main.py                   # Single problem testing
├── evaluate.py               # Training set evaluation (HuggingFace)
├── predict.py                # Full test set prediction (HuggingFace)
├── evaluate_ollama.py        # Training set evaluation (Ollama)
└── predict_ollama.py         # Full test set prediction (Ollama)
```

## Setup

### 1. Install Dependencies

Using uv (recommended):
```bash
uv sync
```

Or using pip:
```bash
pip install -r requirements.txt
```

### 2. Option A: Using HuggingFace API (Default)

Create a `.env` file with your HuggingFace API tokens:
```bash
HUGGINGFACE_HUB_TOKEN_1=your_token_here
HUGGINGFACE_HUB_TOKEN_2=your_token_here  # Optional: for round-robin
HUGGINGFACE_HUB_TOKEN_3=your_token_here  # Optional
HUGGINGFACE_HUB_TOKEN_4=your_token_here  # Optional
HUGGINGFACE_HUB_TOKEN_5=your_token_here  # Optional
```

**Run with HuggingFace:**
```bash
# Test on a single problem
python3 main.py

# Evaluate on first 5 training problems
python3 evaluate.py

# Run on full test set
python3 predict.py
```

### 2. Option B: Using Ollama (Local Testing)

**Install Ollama:**

Visit [ollama.ai](https://ollama.ai) or install via:
```bash
# Linux
curl -fsSL https://ollama.ai/install.sh | sh

# macOS
brew install ollama

# Windows
# Download installer from ollama.ai
```

**Start Ollama:**
```bash
ollama serve
```

**Pull a Llama model:**

For best results (recommended):
```bash
ollama pull llama3.2:3b
```

For fastest inference (may struggle with complex problems):
```bash
ollama pull llama3.2:1b
```

For highest quality (slower, requires more RAM):
```bash
ollama pull llama3.1:8b
```

**Run with Ollama:**
```bash
# Evaluate on first 5 training problems
python3 evaluate_ollama.py

# Run on full test set
python3 predict_ollama.py
```

**Note:** Ollama outputs to `dataset/output_ollama.csv` to avoid overwriting HuggingFace results.

## Model Comparison

| Feature | HuggingFace (Llama 3.1 8B) | Ollama (Llama 3.2 3B) | Ollama (Llama 3.2 1B) |
|---------|---------------------------|----------------------|----------------------|
| **Speed** | Moderate (API latency) | Moderate (local) | Fast (local) |
| **Quality** | Highest (8B parameters) | Good (3B parameters) | Basic (1B parameters) |
| **Cost** | API calls (rate limits) | Free (local) | Free (local) |
| **Setup** | Need API tokens | Need Ollama installed | Need Ollama installed |
| **Use Case** | Production/Final runs | Testing/Development | Quick testing only |
| **Recommended** | ✅ Production | ✅ Development | ⚠️ Simple tests only |

## Available Tools

1. **Python REPL**: Execute single-line Python code with access to:
   - `math`, `itertools`, `Counter`, `defaultdict`
   - List comprehensions and calculations
   - Example: `list(itertools.permutations([1,2,3]))`

2. **SymbolicSolver**: Solve algebraic equations using SymPy
   - Example: `x**2 - 4` (solves x²-4=0)

3. **Finish**: Provide the final answer when problem is solved

## TIR Output Format

The agent expects responses in this format:
```
Rationale: [One concise sentence about what to do next]
Action: [Python REPL | SymbolicSolver | Finish]
Action_Input: [executable code or final answer]
```

## Configuration

### Adjusting Evaluation Size

Edit the `NUM_PROBLEMS_TO_EVALUATE` variable in `evaluate.py` or `evaluate_ollama.py`:
```python
NUM_PROBLEMS_TO_EVALUATE = 10  # Test on first 10 problems
```

### Adjusting Max Iterations

Edit the max retry limit in the verification modules:
```python
if iteration >= 15:  # Change this number
    print("❌ MAX RETRIES REACHED")
```

### Switching Between Backends

**To use HuggingFace:**
```python
from agent.graph import app  # Uses nodes_enhanced.py
```

**To use Ollama:**
```python
from agent.graph_ollama import app  # Uses nodes_ollama.py
```

## Troubleshooting

### Ollama Issues

**"Cannot connect to Ollama"**
```bash
# Make sure Ollama is running
ollama serve
```

**"Model not found"**
```bash
# Pull the model
ollama pull llama3.2:1b

# Verify it's installed
ollama list
```

**"Request timed out"**
- The 1B model might be slow on some hardware
- Try increasing timeout in `nodes_ollama.py`: `timeout=120`

### HuggingFace Issues

**"Model is currently loading"**
- Wait a few moments and retry
- The round-robin system will automatically try other keys

**Rate limit errors**
- Add more API tokens to `.env` (TOKEN_2, TOKEN_3, etc.)
- The system rotates between available keys

## Output Files

- `dataset/output.csv` - Predictions using HuggingFace API
- `dataset/output_ollama.csv` - Predictions using Ollama
- Both files have format: `prediction` column with one answer per row

## Development

### Creating Custom Nodes

1. Copy `agent/nodes_enhanced.py` as a template
2. Modify the `call_*_llm()` function for your LLM backend
3. Create corresponding graph file: `agent/graph_custom.py`
4. Update imports to use your new nodes

### Adding New Tools

1. Create tool file in `tools/` directory
2. Add tool execution logic in `tool_execution()` function
3. Update `tool_router()` to recognize new tool
4. Update system prompt with tool description

## License

This project is for educational and research purposes.

## Acknowledgments

Built on the RARES framework with LangGraph for agent orchestration.
