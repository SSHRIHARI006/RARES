from typing import List, Optional
from typing_extensions import TypedDict

class AgentState(TypedDict):
    """
    RARES State Schema - Aligns with Research Document Table 2.1
    Defines the state of the agent, which is passed between nodes.
    """
    # Input Context
    query: str  # The initial complex logic problem input
    
    # Decomposition Tracking
    current_step: str  # The subproblem currently being addressed by the LLM
    
    # Transparency & Interpretability (Required Deliverable)
    reasoning_trace: List[str]  # Full history of plans, tool calls, and observations
    
    # Execution Feedback
    tool_output: Optional[str]  # The numerical or symbolic result from external execution
    tool_to_use: Optional[str]  # Which tool should be used next (python_repl, symbolic_solver, finish)
    
    # Self-Correction Input
    error_log: Optional[str]  # Records execution traceback or verification failure details
    
    # Robustness Control
    iteration_count: int  # Tracks retry attempts to prevent infinite loops
    
    # Verification State
    verification_result: Optional[str]  # Result of verification (success, failure, max_retries)
    
    # Prediction CSV Output
    final_answer: Optional[str]  # The validated solution