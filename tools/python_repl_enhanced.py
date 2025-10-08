import sys
from io import StringIO
from typing import Any
import math
from collections import Counter, defaultdict
import itertools

def execute_python_repl_enhanced(code: str) -> str:
    if not code or not code.strip():
        return "Error: Empty code"
    
    code = code.strip()
    
    if '\n' in code:
        return "Error: Use single line only. Example: 60 + 90 + 30"
    
    if '=' in code and not any(op in code for op in ['==', '!=', '<=', '>=']):
        return "Error: No variables allowed. Use direct math: 60 + 90 instead of x = 60"
    
    if code.count('(') != code.count(')'):
        return "Error: Unmatched parentheses. Check your expression."
    
    safe_builtins = {
        '__builtins__': {
            'abs': abs, 'all': all, 'any': any, 'bool': bool,
            'dict': dict, 'enumerate': enumerate, 'filter': filter,
            'float': float, 'int': int, 'len': len, 'list': list,
            'map': map, 'max': max, 'min': min, 'pow': pow,
            'range': range, 'round': round, 'set': set,
            'sorted': sorted, 'str': str, 'sum': sum,
            'tuple': tuple, 'zip': zip,
        }
    }
    
    namespace = {
        'math': math,
        'itertools': itertools,
        'Counter': Counter,
        'defaultdict': defaultdict,
    }
    namespace.update(safe_builtins)
    
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    
    try:
        result = eval(code, namespace)
        output = sys.stdout.getvalue()
        sys.stdout = old_stdout
        
        if output:
            return output.strip()
        else:
            if isinstance(result, float):
                if abs(result - round(result)) < 0.01:
                    return str(int(round(result)))
                return f"{result:.2f}"
            return str(result)
            
    except SyntaxError as e:
        sys.stdout = old_stdout
        if 'invalid syntax' in str(e):
            return f"Error: Invalid syntax. Use simple math like: 100 * 0.98"
        return f"Error: Syntax problem - {str(e)}"
        
    except NameError as e:
        sys.stdout = old_stdout
        return f"Error: Unknown name. Use numbers or functions like max(), sum()"
        
    except ZeroDivisionError:
        sys.stdout = old_stdout
        return "Error: Cannot divide by zero"
        
    except TypeError as e:
        sys.stdout = old_stdout
        return f"Error: Type mismatch. Check your operation."
        
    except Exception as e:
        sys.stdout = old_stdout
        error_type = type(e).__name__
        
        if 'too many' in str(e).lower():
            return "Error: Too complex. Break into simpler steps."
        
        return f"Error: {error_type} - Try simpler expression"

def execute_python_repl(code: str) -> str:
    return execute_python_repl_enhanced(code)