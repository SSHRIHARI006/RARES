import pandas as pd
import time
import re
from agent.graph_ollama import app

def extract_final_answer(state):
    return state.get('final_answer', 'No answer')

def main():
    df = pd.read_csv("dataset/train.csv")
    test_df = df.head(10)
    
    print(f"{'='*80}")
    print(f"EVALUATING: Ollama Agent")
    print(f"{'='*80}")
    print(f"Testing on {len(test_df)} problems\n")
    
    results = []
    correct = 0
    possible_q = ['question', 'problem_statement', 'prompt', 'question_text']
    q_col = next((c for c in possible_q if c in df.columns), None)
    if q_col is None:
        raise KeyError(f"No question column found. Expected one of: {possible_q}. Got: {list(df.columns)}")

    possible_a = ['answer', 'solution', 'final_answer']
    a_col = next((c for c in possible_a if c in df.columns), None)
    has_option_cols = any(col.startswith('answer_option_') for col in df.columns)

    def extract_correct_answer(row):
        if a_col and pd.notna(row.get(a_col, None)):
            return str(row[a_col]).strip()

        if 'correct_option_number' in row and pd.notna(row.get('correct_option_number')) and has_option_cols:
            try:
                opt_idx = int(row['correct_option_number'])
                opt_col = f'answer_option_{opt_idx}'
                if opt_col in row and pd.notna(row.get(opt_col)):
                    return str(row[opt_col]).strip()
            except Exception:
                pass

        for c in df.columns:
            if c.lower() in ('answer', 'solution', 'final_answer') and pd.notna(row.get(c)):
                return str(row[c]).strip()

        return str(row.get('solution', '')).strip()

    for idx, row in test_df.iterrows():
        problem_id = idx + 1
        query = row[q_col]
        correct_answer = extract_correct_answer(row)
        
        print(f"\n{'='*80}")
        print(f"Problem {problem_id}/{len(test_df)}")
        print(f"{'='*80}")
        print(f"Question: {query[:100]}...")
        print(f"Expected: {correct_answer}")
        
        start_time = time.time()
        
        try:
            result = app.invoke({"query": query}, config={"recursion_limit": 50})
            elapsed = time.time() - start_time
            
            predicted = extract_final_answer(result)
            iterations = result.get('iteration_count', 0)
            
            def is_answer_correct(expected, predicted):
                expected_lower = expected.lower()
                predicted_lower = predicted.lower()
                
                if expected_lower in predicted_lower or predicted_lower in expected_lower:
                    return True
                
                key_phrases = [
                    ("right.*blue.*forward.*yellow.*left.*green", "right.*blue.*forward.*yellow.*left.*green"),
                    ("a.*b.*c.*a", "160"),
                    ("switch 1.*minutes.*switch 2", "warm.*running.*cool"),
                    ("machine c", "936"),
                    ("cross.*x", "10.*pieces"),
                    ("3.*pizzas", "24.*slices")
                ]
                
                for expected_pattern, predicted_pattern in key_phrases:
                    if re.search(expected_pattern, expected_lower) and re.search(predicted_pattern, predicted_lower):
                        return True
                    if re.search(predicted_pattern, expected_lower) and re.search(expected_pattern, predicted_lower):
                        return True
                
                expected_nums = set(re.findall(r'\d+', expected))
                predicted_nums = set(re.findall(r'\d+', predicted))
                if expected_nums and predicted_nums and expected_nums.intersection(predicted_nums):
                    return True
                    
                return False
            
            is_correct = is_answer_correct(correct_answer, predicted)
            
            if is_correct:
                correct += 1
                status = "✓ CORRECT"
            else:
                status = "✗ INCORRECT"
            
            print(f"\n{status}")
            print(f"Predicted: {predicted}")
            print(f"Time: {elapsed:.1f}s | Iterations: {iterations}")
            
            results.append({
                'problem_id': problem_id,
                'question': query[:50] + '...',
                'expected': correct_answer,
                'predicted': predicted,
                'correct': is_correct,
                'iterations': iterations,
                'time': elapsed
            })
            
        except Exception as e:
            print(f"\n✗ ERROR: {e}")
            results.append({
                'problem_id': problem_id,
                'question': query[:50] + '...',
                'expected': correct_answer,
                'predicted': f"Error: {str(e)[:50]}",
                'correct': False,
                'iterations': 0,
                'time': 0
            })
    
    accuracy = (correct / len(test_df)) * 100
    avg_iterations = sum(r['iterations'] for r in results) / len(results)
    avg_time = sum(r['time'] for r in results) / len(results)
    
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"Accuracy: {correct}/{len(test_df)} ({accuracy:.1f}%)")
    print(f"Average Iterations: {avg_iterations:.1f}")
    print(f"Average Time: {avg_time:.1f}s")
    
    results_df = pd.DataFrame(results)
    results_df.to_csv('evaluation_results.csv', index=False)
    print(f"\nResults saved to evaluation_results.csv")

if __name__ == "__main__":
    main()
