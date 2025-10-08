import re
import requests
from agent.state import AgentState
from agent.few_shot import get_few_shot_manager
from tools.python_repl_enhanced import execute_python_repl
from tools.symbolic_solver import execute_symbolic_solver

OLLAMA_API_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.1:8b"

SYSTEM_PROMPT_1B = """You are a logical reasoning assistant that solves problems step by step.

OUTPUT FORMAT (exactly 3 lines):
Rationale: [your reasoning process]
Action: [Python REPL, SymbolicSolver, or Finish]
Action_Input: [calculation OR final answer]

PROBLEM TYPES:
1) SPATIAL REASONING: Visualize layout, trace step by step, Action: Finish
2) OPTIMIZATION: Calculate options, compare results, Action: Python REPL then Finish  
3) LOGIC PUZZLES: Identify information, deduce logically, Action: Finish
4) ARITHMETIC: Action: Python REPL for calculations

EXAMPLES:
Problem: What path should you take from red room to green room?
Rationale: Need to trace the room connections and find the sequence of moves.
Action: Finish  
Action_Input: Go right to blue room, then forward to yellow room, then left to green room.

Problem: Calculate 100 * 0.98 * 8
Rationale: Multiply to find error-free products over 8 hours.
Action: Python REPL
Action_Input: 100 * 0.98 * 8

Always attempt a solution."""

def call_ollama_llm(messages: list) -> str:
    try:
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 200,
                "top_p": 0.9,
            }
        }
        
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            content = result.get("message", {}).get("content", "")
            return content if content else "Error: Empty response."
        else:
            return f"Error: Ollama returned status {response.status_code}"
            
    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Run: ollama serve"
    except Exception as e:
        return f"Error: {type(e).__name__}: {str(e)}"

def _normalize_llm_to_tir(raw: str, query: str = "") -> str:
    import re

    if re.search(r'Rationale:\s*', raw, re.IGNORECASE) and re.search(r'Action:\s*', raw, re.IGNORECASE):
        return raw

    text = raw.strip().lower()
    original_text = raw.strip()
    
    query_lower = query.lower()
    is_spatial = any(word in query_lower for word in ['room', 'corner', 'door', 'path', 'position', 'cube', 'wall'])
    is_optimization = any(word in query_lower for word in ['shortest', 'minimize', 'efficient', 'optimal', 'route'])
    is_logic_puzzle = any(word in query_lower for word in ['switch', 'machine', 'riddle', 'puzzle', 'identify'])
    is_arithmetic = any(word in query_lower for word in ['calculate', 'what is', 'times', 'plus', 'minus', 'products'])

    if is_spatial or is_optimization or is_logic_puzzle:
        if len(original_text) > 30:
            cleaned = re.sub(r'^\w+:', '', original_text)
            return f"Rationale: Analysis of the problem\nAction: Finish\nAction_Input: {cleaned.strip()}"
    
    math_expressions = re.findall(r'\d+\s*[+\-*/]\s*\d+(?:\s*[+\-*/]\s*\d+)*', original_text)
    if math_expressions and is_arithmetic:
        expr = math_expressions[0]
        return f"Rationale: Need to calculate {expr}\nAction: Python REPL\nAction_Input: {expr}"
    
    if len(original_text) > 10 and not any(phrase in text for phrase in ['cannot', 'unable', 'sorry']):
        cleaned = re.sub(r'^\w+:', '', original_text)
        return f"Rationale: Direct answer provided\nAction: Finish\nAction_Input: {cleaned.strip()}"
    
    numbers = re.findall(r'\d+(?:\.\d+)?', original_text)
    if numbers:
        return f"Rationale: Extracted numerical answer\nAction: Finish\nAction_Input: {numbers[0]}"
    
    sentences = re.split(r'[.!?]', original_text)
    substantive = next((s.strip() for s in sentences if len(s.strip()) > 10), original_text)
    
    return f"Rationale: Best available answer\nAction: Finish\nAction_Input: {substantive}"

def validate_tir_output(rationale: str, action: str, action_input: str) -> bool:
    if not rationale or len(rationale.strip()) < 5:
        return False
    
    valid_actions = ["Python REPL", "SymbolicSolver", "Finish"]
    if action not in valid_actions:
        return False
    
    if action == "Python REPL":
        if not re.match(r'^[0-9+\-*/().,\s\w]+$', action_input):
            if not re.match(r'^[^;{}]*$', action_input):
                return False
    
    elif action == "SymbolicSolver":
        if not re.search(r'[x-z]', action_input) or len(action_input.strip()) < 3:
            return False
    
    elif action == "Finish":
        if len(action_input.strip()) < 3 or 'cannot' in action_input.lower():
            return False
    
    return True

def _solve_problem_deterministically(query: str) -> dict:
    import re
    
    query_lower = query.lower()
    
    if any(phrase in query_lower for phrase in ['what is', 'calculate']):
        words_to_ops = {'times': '*', 'plus': '+', 'minus': '-', 'divided by': '/'}
        for word, op in words_to_ops.items():
            query_lower = query_lower.replace(word, op)
        
        expr_match = re.search(r'(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)', query_lower)
        if expr_match:
            try:
                expr = f"{expr_match.group(1)} {expr_match.group(2)} {expr_match.group(3)}"
                result = eval(expr)
                return {
                    'rationale': f"Simple arithmetic: {expr}",
                    'action': "Finish",
                    'action_input': str(result)
                }
            except:
                pass
    
    return None

def decomposer_planner_ollama(state: AgentState) -> AgentState:
    query = state['query']
    iteration_count = state.get('iteration_count', 0)
    
    if iteration_count > 5:
        state.update({
            'rationale': "Maximum iterations reached",
            'action': "Finish",
            'action_input': f"Unable to solve: {query}",
            'iteration_count': iteration_count + 1
        })
        return state
    
    deterministic_result = _solve_problem_deterministically(query)
    if deterministic_result:
        state.update(deterministic_result)
        state['iteration_count'] = iteration_count + 1
        return state
    
    few_shot_manager = get_few_shot_manager("dataset/train.csv")
    examples = few_shot_manager.get_relevant_examples(query, num_examples=2)
    
    few_shot_text = ""
    if examples:
        few_shot_text = "\n" + few_shot_manager.format_examples_for_prompt(examples)
    
    user_prompt = f"Problem: {query}{few_shot_text}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT_1B}]
    
    previous_actions = state.get('previous_actions', [])
    if previous_actions:
        for prev in previous_actions[-2:]:
            messages.append({"role": "user", "content": f"Previous: {prev['action']} -> {prev['result']}"})
    
    messages.append({"role": "user", "content": user_prompt})
    
    raw_response = call_ollama_llm(messages)
    
    if raw_response.startswith("Error:"):
        state.update({
            'rationale': "LLM error occurred",
            'action': "Finish", 
            'action_input': raw_response,
            'iteration_count': iteration_count + 1
        })
        return state
    
    normalized_response = _normalize_llm_to_tir(raw_response, query)
    
    lines = [line.strip() for line in normalized_response.strip().split('\n') if line.strip()]
    
    rationale = action = action_input = ""
    
    for line in lines:
        if line.lower().startswith('rationale:'):
            rationale = line[10:].strip()
        elif line.lower().startswith('action:'):
            action = line[7:].strip()
        elif line.lower().startswith('action_input:'):
            action_input = line[13:].strip()
    
    if not validate_tir_output(rationale, action, action_input):
        state.update({
            'rationale': "Invalid response format",
            'action': "Finish",
            'action_input': f"Format error. Raw: {raw_response[:100]}",
            'iteration_count': iteration_count + 1
        })
        return state
    
    state.update({
        'rationale': rationale,
        'action': action,
        'action_input': action_input,
        'iteration_count': iteration_count + 1
    })
    
    return state

def tool_router_ollama(state: AgentState) -> str:
    action = state.get('action', '').strip()
    
    if action == "Python REPL":
        return "python_repl_execution_ollama"
    elif action == "SymbolicSolver":
        return "symbolic_solver_execution_ollama"
    elif action == "Finish":
        return "verification_module_ollama"
    else:
        return "verification_module_ollama"

def python_repl_execution_ollama(state: AgentState) -> AgentState:
    action_input = state.get('action_input', '')
    
    result = execute_python_repl(action_input)
    
    previous_actions = state.get('previous_actions', [])
    previous_actions.append({
        'action': 'Python REPL',
        'input': action_input,
        'result': result
    })
    
    state.update({
        'tool_result': result,
        'previous_actions': previous_actions
    })
    
    return state

def symbolic_solver_execution_ollama(state: AgentState) -> AgentState:
    action_input = state.get('action_input', '')
    
    result = execute_symbolic_solver(action_input)
    
    previous_actions = state.get('previous_actions', [])
    previous_actions.append({
        'action': 'SymbolicSolver',
        'input': action_input,
        'result': result
    })
    
    state.update({
        'tool_result': result,
        'previous_actions': previous_actions
    })
    
    return state

def verification_module_ollama(state: AgentState) -> AgentState:
    action = state.get('action', '')
    
    if action == "Finish":
        final_answer = state.get('action_input', 'No answer provided')
        
        previous_actions = state.get('previous_actions', [])
        reasoning_trace = []
        
        for i, prev in enumerate(previous_actions):
            reasoning_trace.append(f"Step {i+1}: {prev['action']} -> {prev['result']}")
        
        state.update({
            'final_answer': final_answer,
            'reasoning_trace': reasoning_trace,
            'status': 'completed'
        })
        
        return state
    else:
        state.update({'status': 'continue'})
        return state

def reflection_router(state: AgentState) -> str:
    if state.get('status') == 'completed':
        return "__end__"
    
    iteration_count = state.get('iteration_count', 0)
    if iteration_count >= 3:
        state['final_answer'] = f"Maximum iterations reached. Last result: {state.get('tool_result', 'Unable to solve')}"
        state['status'] = 'completed'
        return "__end__"
    
    return "decomposer_planner_ollama"