import pandas as pd
import time
from agent.graph_ollama import app

def extract_final_answer(state):
    return state.get('final_answer', 'No answer')

def main():
    test_df = pd.read_csv("dataset/test.csv")
    
    print(f"{'='*80}")
    print(f"GENERATING PREDICTIONS")
    print(f"{'='*80}")
    print(f"Test set size: {len(test_df)} problems")
    print(f"Output: dataset/output.csv\n")
    
    predictions = []
    start_total = time.time()
    
    for idx, row in test_df.iterrows():
        problem_num = idx + 1
        query = row['question']
        
        print(f"\n[{problem_num}/{len(test_df)}] Processing...")
        print(f"Question: {query[:80]}...")
        
        try:
            result = app.invoke({"query": query})
            prediction = extract_final_answer(result)
            iterations = result.get('iteration_count', 0)
            
            print(f"Answer: {prediction[:50]}... ({iterations} iterations)")
            
        except Exception as e:
            print(f"Error: {e}")
            prediction = "Error"
        
        predictions.append(prediction)
        
        if problem_num % 10 == 0:
            elapsed = time.time() - start_total
            avg_time = elapsed / problem_num
            remaining = (len(test_df) - problem_num) * avg_time
            print(f"\n--- Progress: {problem_num}/{len(test_df)} | "
                  f"Elapsed: {elapsed/60:.1f}min | "
                  f"ETA: {remaining/60:.1f}min ---")
    
    # Create output dataframe
    output_df = pd.DataFrame({
        'prediction': predictions
    })
    
    output_path = "dataset/output.csv"
    output_df.to_csv(output_path, index=False)
    
    total_time = time.time() - start_total
    
    print(f"\n{'='*80}")
    print(f"COMPLETED")
    print(f"{'='*80}")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Average per problem: {total_time/len(test_df):.1f} seconds")
    print(f"Output saved to: {output_path}")

if __name__ == "__main__":
    main()
