import pandas as pd
import time
from agent.graph_ollama import app
from agent.nodes_ollama import call_ollama_llm, SYSTEM_PROMPT_1B

def extract_final_answer(state):
    # Prefer final_answer if it is meaningful, otherwise fall back to raw model output
    final_answer = state.get('final_answer', None)
    # If final_answer is missing or is 'No answer', try to use the raw model output
    if not final_answer or final_answer.strip().lower() == 'no answer':
        # Try to get the raw model output from the last tool_result or rationale
        for key in ['tool_result', 'rationale', 'raw_output', 'action_input']:
            val = state.get(key, None)
            if val and isinstance(val, str) and len(val.strip()) > 0:
                print(f"[DEBUG] extract_final_answer fallback: using {key}: {val[:80]}...")
                return val
        print("[DEBUG] extract_final_answer: no usable answer found, returning empty string.")
        return ''
    print(f"[DEBUG] extract_final_answer: using final_answer: {final_answer[:80]}...")
    return final_answer

def extract_solution_and_option(answer_text):
    rationale = ""
    answer_option = ""
    if answer_text:
        import re
        # Extract all rationale sections (sometimes there are multiple)
        rationale_matches = re.findall(r'Rationale:(.*?)(?:\n[Aa]ction:|\nAnswer option:|\nAction_Input:|$)', answer_text, re.DOTALL)
        if rationale_matches:
            # Join all rationale sections, remove duplicates, and clean up
            rationale = '\n'.join([r.strip() for r in rationale_matches if r.strip()])
            # Remove repeated 'Rationale for the correct answer:'
            rationale = re.sub(r'Rationale for the correct answer:', '', rationale, flags=re.IGNORECASE).strip()
        # Extract answer option (single line)
        answer_option_match = re.search(r'Answer option:\s*(.*)', answer_text)
        if answer_option_match:
            answer_option = answer_option_match.group(1).strip()
        # Fallback: if answer_option is still empty, try to extract a number or phrase at the end
        if not answer_option:
            match = re.search(r'answer\s*is\s*([0-9]+)', answer_text, re.IGNORECASE)
            if match:
                answer_option = match.group(1)
            else:
                # Try to find a number in the last line
                lines = [l.strip() for l in answer_text.split('\n') if l.strip()]
                if lines:
                    last_line = lines[-1]
                    num_match = re.search(r'([0-9]+)$', last_line)
                    if num_match:
                        answer_option = num_match.group(1)
        print(f"[DEBUG] Extracted rationale: {rationale[:80]}...\n[DEBUG] Extracted answer_option: {answer_option}")
    return rationale, answer_option

def main():
    test_df = pd.read_csv("dataset/test.csv")
    
    print(f"{'='*80}")
    print(f"GENERATING PREDICTIONS")
    print(f"{'='*80}")
    print(f"Test set size: {len(test_df)} problems")
    print(f"Output: dataset/output.csv\n")
    
    output_path = "dataset/output.csv"
    start_total = time.time()
    output_rows = []
    try:
        for idx, row in test_df.iterrows():
            problem_num = idx + 1
            # Use the correct column name for the question
            if 'question' in row:
                query = row['question']
            elif 'problem_statement' in row:
                query = row['problem_statement']
            else:
                raise KeyError('No valid question column found in test.csv')
            print(f"\n[{problem_num}/{len(test_df)}] Processing...")
            print(f"Question: {query[:80]}...")
            topic = row['topic'] if 'topic' in row else ''
            problem_statement = row['problem_statement'] if 'problem_statement' in row else ''
            try:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT_1B},
                    {"role": "user", "content": f"Problem: {query}"}
                ]
                prediction = call_ollama_llm(messages)
                print(f"[DEBUG] Raw model output for problem {problem_num}:\n{prediction}\n---")
                solution, answer_option = extract_solution_and_option(prediction)
                print(f"Answer: {solution[:50]}... Option: {answer_option}")
            except Exception as e:
                print(f"Error: {e}")
                solution = ""
                answer_option = ""
            output_rows.append({
                'topic': topic,
                'problem_statement': problem_statement,
                'solution': solution,
                'correct_option': answer_option
            })
            # Save progress after each prediction
            output_df = pd.DataFrame(output_rows)
            output_df.to_csv(output_path, index=False)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving progress...")
        output_df = pd.DataFrame(output_rows)
        output_df.to_csv(output_path, index=False)
        print(f"Partial results saved to: {output_path}")
        return
    
    total_time = time.time() - start_total
    
    print(f"\n{'='*80}")
    print(f"COMPLETED")
    print(f"{'='*80}")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Average per problem: {total_time/len(test_df):.1f} seconds")
    print(f"Output saved to: {output_path}")

if __name__ == "__main__":
    main()
