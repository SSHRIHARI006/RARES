import re
import requests
from agent.state import AgentState
from agent.few_shot import get_few_shot_manager
from tools.python_repl_enhanced import execute_python_repl
from tools.symbolic_solver import execute_symbolic_solver

OLLAMA_API_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:3b"  # Using smaller, faster model

SYSTEM_PROMPT_1B = """You are a logical reasoning expert that solves problems step by step and ALWAYS provides complete, detailed answers. Your answers must match the exact format from the examples.

OUTPUT FORMAT (exactly 4 lines):
Rationale: [your detailed reasoning process, showing each step]
Action: Finish
Action_Input: [Your answer MUST include: For Maria's scheduling problem - exact start/end times for each task and total duration. For spatial problems - complete sequence of movements. For calculations - all steps and final result.]
Answer option: [The number (1-5) or the exact text of the correct answer option from the provided list. Always select the best match.]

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
Answer option: Right, Forward, Left

Problem: Calculate 100 * 0.98 * 8
Rationale: Multiply to find error-free products over 8 hours.
Action: Python REPL
Action_Input: 100 * 0.98 * 8
Answer option: 784

Problem: You have four rods of different lengths: 8 cm, 5 cm, 12 cm, and 3 cm. You must create a three-dimensional shape with all four rods so that each rod is connected to two others at its ends, forming a closed structure with triangular faces. How many distinct shapes can you form, considering that two shapes are distinct if they cannot be rotated or mirrored to look identical?
Rationale: Consider all possible topologies and count distinct arrangements. Only one arrangement is possible for a tetrahedron, and one for an octahedron, so the answer is 2.
Action: Finish
Action_Input: There are 2 distinct three-dimensional shapes that can be formed with four rods.
Answer option: 2

Always attempt a solution and always select the best answer option from the provided list."""

def call_ollama_llm(messages: list) -> str:
    try:
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 2048,  # Increased for longer responses
                "top_p": 0.9,
                "stop": ["\nQ:", "Question:"]  # Stop at new questions
            }
        }
        print(f"[DEBUG] Sending payload to Ollama: {payload}")
        
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=60)  # Increased timeout
        print(f"[DEBUG] Response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"[DEBUG] Full Ollama response: {result}")
            
            # Try both possible response formats
            content = result.get("response", "")  # New Ollama format
            if not content:
                message = result.get("message", {})
                if isinstance(message, dict):
                    content = message.get("content", "")
                elif isinstance(message, str):
                    content = message
                    
            if not content:
                print("[DEBUG] No content found in response")
                return "Error: Empty response from Ollama"
                
            print(f"[DEBUG] Extracted content: {content}")
            return content
        else:
            return f"Error: Ollama returned status {response.status_code}"
            
    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Run: ollama serve"
    except Exception as e:
        return f"Error: {type(e).__name__}: {str(e)}"

def _normalize_llm_to_tir(raw: str, query: str = "") -> str:
    print(f"[DEBUG] Normalizing response: {raw}")
    
    # Clean and check the text
    text = raw.strip()
    if not text or len(text) < 10:
        print("[DEBUG] Response too short or empty")
        return "Rationale: No meaningful response\nAction: Finish\nAction_Input: Unable to generate a meaningful response"

    # If it's just a three-line response with Action: Finish, force it to be complete
    if "Action: Finish" in text and text.count('\n') <= 4:
        print("[DEBUG] Converting short response to complete answer")
        return f"Rationale: Needs complete answer\nAction: Python REPL\nAction_Input: 1"  # Force another iteration

    # If it contains both calculation and final solution, extract the solution
    if "Therefore" in text or "final answer" in text.lower():
        # Look for the conclusion after "Therefore" or similar words
        conclusion = re.split(r'Therefore[,:]|In conclusion[,:]|Thus[,:]', text)[-1].strip()
        if conclusion:
            return f"Rationale: Complete solution found\nAction: Finish\nAction_Input: {conclusion}"
    
    # If the response already contains Python REPL with a final answer
    if "Action: Python REPL" in text and any(marker in text.lower() for marker in ["answer:", "result:", "solution:"]):
        # Extract the calculation result or final answer
        result = re.search(r'(?:answer|result|solution):\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        if result:
            return f"Rationale: Calculation complete\nAction: Finish\nAction_Input: {result.group(1).strip()}"
    
    # Return if already in correct format
    if all(marker in text for marker in ["Rationale:", "Action:", "Action_Input:"]):
        print("[DEBUG] Response already in correct format")
        return text
    
    # Look for structured timing information
    time_sequence = []
    time_matches = re.finditer(r'(\d+(?::\d+)?(?:\s*[AP]M)?)\s*[-:]\s*([^,\n]+)', text)
    for match in time_matches:
        time_sequence.append(f"{match.group(1)}: {match.group(2)}")
    
    if time_sequence:
        answer = "Timeline:\n" + "\n".join(time_sequence)
        return f"Rationale: Found time sequence\nAction: Finish\nAction_Input: {answer}"
    
    # For substantial responses that look like solutions
    if len(text) > 50 and not any(phrase in text.lower() for phrase in ['cannot', 'unable', 'sorry']):
        # Try to find a conclusion or final statement
        sentences = text.split('.')
        final_statement = next((s.strip() for s in reversed(sentences) if len(s.strip()) > 20 and not s.strip().startswith('Action')), text)
        return f"Rationale: Solution found\nAction: Finish\nAction_Input: {final_statement}"
    
    # If we can't find anything better, return the best chunk of text
    lines = text.split("\n")
    best_line = next((line for line in lines if len(line.strip()) > 20), text)
    return f"Rationale: Best available answer\nAction: Finish\nAction_Input: {best_line}"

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
    final_answer = state.get('action_input', '').strip()
    if not final_answer or final_answer.lower() in ["no answer", "unable to generate a meaningful response"]:
        final_answer = state.get('tool_result', '').strip() or state.get('rationale', '').strip()
    if not final_answer:
        final_answer = "No answer"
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

def reflection_router(state: AgentState) -> str:
    if state.get('status') == 'completed':
        return "__end__"
    # Only allow one iteration
    iteration_count = state.get('iteration_count', 0)
    if iteration_count >= 1:
        state['final_answer'] = state.get('action_input', 'No answer')
        state['status'] = 'completed'
        return "__end__"
    return "decomposer_planner_ollama"