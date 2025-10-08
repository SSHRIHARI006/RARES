from __future__ import annotations

import csv
import json
import re
from typing import List, Dict, Optional

try:
    import pandas as pd
except Exception:
    pd = None

_few_shot_manager: Optional['FewShotManager'] = None

def get_few_shot_manager(train_csv_path: str = "dataset/train.csv") -> 'FewShotManager':
    global _few_shot_manager
    if _few_shot_manager is None:
        _few_shot_manager = FewShotManager(train_csv_path)
    return _few_shot_manager

class FewShotManager:
    def __init__(self, train_csv_path: str = "dataset/train.csv"):
        self.train_csv_path = train_csv_path
        self.examples: List[Dict] = []
        self.examples_by_topic: Dict[str, List[Dict]] = {}
        self.topic_keywords = {
            'Spatial reasoning': ['room', 'corner', 'position', 'place', 'cube', 'distance', 'layout'],
            'Optimization': ['shortest', 'optimal', 'minimize', 'maximum', 'efficient', 'route'],
            'Logic puzzle': ['switch', 'riddle', 'puzzle', 'identify', 'determine', 'find which'],
            'Arithmetic': ['calculate', 'what is', 'plus', 'times', 'minus', 'divided', 'products']
        }
        self._load_examples()

    def _load_examples(self):
        try:
            if pd is not None:
                df = pd.read_csv(self.train_csv_path)
                df.columns = [col.lower().replace(' ', '_') for col in df.columns]
                self.examples = df.to_dict('records')
            else:
                with open(self.train_csv_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        row = {k.lower().replace(' ', '_'): v for k, v in row.items()}
                        self.examples.append(row)
        except (FileNotFoundError, Exception):
            self.examples = []

        for example in self.examples:
            topic = self._classify_topic(example)
            if topic not in self.examples_by_topic:
                self.examples_by_topic[topic] = []
            self.examples_by_topic[topic].append(example)

    def _classify_topic(self, example) -> str:
        question_text = str(example.get('question', '') or example.get('problem_statement', '')).lower()
        
        for topic, keywords in self.topic_keywords.items():
            if any(keyword in question_text for keyword in keywords):
                return topic
        return 'General'

    def get_relevant_examples(self, query: str, num_examples: int = 2) -> List[Dict]:
        if not self.examples:
            return []
        
        query_lower = query.lower()
        for topic, keywords in self.topic_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                topic_examples = self.examples_by_topic.get(topic, [])
                if topic_examples:
                    return topic_examples[:num_examples]
        
        return self.examples[:num_examples]

    def format_examples_for_prompt(self, examples: List[Dict]) -> str:
        if not examples:
            return ""
        
        formatted = "\nRelevant examples:\n"
        for i, ex in enumerate(examples, 1):
            question_col = next((col for col in ['question', 'problem_statement', 'prompt'] if col in ex), None)
            answer_col = next((col for col in ['answer', 'solution', 'final_answer'] if col in ex), None)
            
            if question_col and answer_col:
                question = str(ex.get(question_col, ''))[:100] + "..."
                answer_text = str(ex.get(answer_col, ''))
                calc_steps = self._extract_calc_steps(answer_text)
                
                formatted += f"\nExample {i}:\nQ: {question}\nA: {calc_steps}\n"
        
        return formatted

    def _extract_calc_steps(self, text: str) -> str:
        sentences = re.split(r'[.!?]', str(text))
        calc_sentences = [s.strip() for s in sentences 
                         if re.search(r'\d+[\+\-\*/]\d+|calculate|multiply|add|subtract', s.lower())]
        
        if calc_sentences:
            return '. '.join(calc_sentences[:2])
        
        return str(text)[:50] + "..." if len(str(text)) > 50 else str(text)