from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes_ollama import (
    decomposer_planner_ollama,
    tool_router_ollama,
    python_repl_execution_ollama,
    symbolic_solver_execution_ollama,
    verification_module_ollama,
    reflection_router,
)

workflow = StateGraph(AgentState)

workflow.add_node("decomposer_planner_ollama", decomposer_planner_ollama)
workflow.add_node("python_repl_execution_ollama", python_repl_execution_ollama)
workflow.add_node("symbolic_solver_execution_ollama", symbolic_solver_execution_ollama)
workflow.add_node("verification_module_ollama", verification_module_ollama)

workflow.set_entry_point("decomposer_planner_ollama")

workflow.add_conditional_edges(
    "decomposer_planner_ollama",
    tool_router_ollama,
    {
        "python_repl_execution_ollama": "python_repl_execution_ollama",
        "symbolic_solver_execution_ollama": "symbolic_solver_execution_ollama",
        "verification_module_ollama": "verification_module_ollama"
    }
)
workflow.add_conditional_edges(
    "python_repl_execution_ollama", 
    reflection_router,
    {
        "decomposer_planner_ollama": "decomposer_planner_ollama",
        "__end__": END
    }
)
workflow.add_conditional_edges(
    "symbolic_solver_execution_ollama", 
    reflection_router,
    {
        "decomposer_planner_ollama": "decomposer_planner_ollama",
        "__end__": END
    }
)
workflow.add_conditional_edges(
    "verification_module_ollama", 
    reflection_router,
    {
        "decomposer_planner_ollama": "decomposer_planner_ollama",
        "__end__": END
    }
)

app = workflow.compile()
