def execute_symbolic_solver(equation: str) -> str:
    try:
        from sympy import sympify, solve
    except Exception:
        return "Error: sympy is not installed. Install sympy or use the Python REPL tool for numeric calculations."

    try:
        expr = sympify(equation, evaluate=False)
        solution = solve(expr)
        return str(solution)
    except Exception as e:
        return f"Error: {e}"