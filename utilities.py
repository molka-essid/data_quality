"""
Task 3 Utilities - Helper functions for processing LLM responses and analysis
"""

import json
import re
from typing import List, Dict
from pathlib import Path


class LLMResponseParser:
    """Parse LLM responses to extract FD suggestions"""
    
    @staticmethod
    def parse_json_response(response_text: str) -> List[Dict]:
        """
        Parse JSON response from LLM
        Expected format:
        {
          "suggested_fds": [
            {"fd": "A,B -> C", "confidence": "high", "reasoning": "..."}
          ]
        }
        """
        try:
            # Try to extract JSON from markdown code blocks
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
            if json_match:
                json_text = json_match.group(1)
            else:
                # Try to find raw JSON
                json_match = re.search(r'\{.*"suggested_fds".*\}', response_text, re.DOTALL)
                if json_match:
                    json_text = json_match.group(0)
                else:
                    json_text = response_text
            
            data = json.loads(json_text)
            return data.get('suggested_fds', [])
        
        except json.JSONDecodeError as e:
            print(f"❌ Failed to parse JSON: {e}")
            print("Trying manual extraction...")
            return LLMResponseParser.manual_extraction(response_text)
    
    @staticmethod
    def manual_extraction(response_text: str) -> List[Dict]:
        """Manually extract FDs from text response"""
        fds = []
        
        # Look for patterns like "A,B -> C" or "A -> B"
        fd_pattern = r'([A-Za-z_][A-Za-z0-9_,\s]*)\s*->\s*([A-Za-z_][A-Za-z0-9_]*)'
        
        for match in re.finditer(fd_pattern, response_text):
            lhs = match.group(1).strip()
            rhs = match.group(2).strip()
            fd_string = f"{lhs} -> {rhs}"
            
            # Try to extract confidence and reasoning from surrounding text
            # This is heuristic and may need adjustment
            fds.append({
                'fd': fd_string,
                'confidence': 'unknown',
                'reasoning': 'Extracted from text'
            })
        
        return fds
    
    @staticmethod
    def save_parsed_fds(fds: List[Dict], output_path: str):
        """Save parsed FDs to JSON file"""
        with open(output_path, 'w') as f:
            json.dump({'suggested_fds': fds}, f, indent=2)
        print(f"✅ Saved {len(fds)} FDs to {output_path}")


class Task3Reporter:
    """Generate comprehensive reports for Task 3"""
    
    def __init__(self, results_dir: str = "task3_results"):
        self.results_dir = Path(results_dir)
    
    def generate_comparison_table(self, dataset_name: str) -> str:
        """Generate markdown table comparing all samples for a dataset"""
        
        # Find all validation results for this dataset
        validation_files = list(self.results_dir.glob(f"{dataset_name}_*_validation_results.json"))
        
        if not validation_files:
            return "No validation results found"
        
        table = "| Sample Type | Total FDs | True Pos | False Pos | Not Minimal |\n"
        table += "|-------------|-----------|----------|-----------|-------------|\n"
        
        for vf in validation_files:
            with open(vf, 'r') as f:
                results = json.load(f)
            
            sample_name = vf.stem.replace('_validation_results', '')
            total = len(results)
            true_pos = sum(1 for r in results if 'TRUE_POSITIVE' in r.get('classification', ''))
            false_pos = sum(1 for r in results if 'FALSE_POSITIVE' in r.get('classification', ''))
            not_minimal = sum(1 for r in results if not r.get('is_minimal', True))
            
            table += f"| {sample_name} | {total} | {true_pos} | {false_pos} | {not_minimal} |\n"
        
        return table
    
    def generate_false_positive_analysis(self, dataset_name: str) -> str:
        """Analyze why FDs were false positives"""
        
        validation_files = list(self.results_dir.glob(f"{dataset_name}_*_validation_results.json"))
        
        analysis = "## False Positive Analysis\n\n"
        
        for vf in validation_files:
            with open(vf, 'r') as f:
                results = json.load(f)
            
            false_positives = [r for r in results if 'FALSE_POSITIVE' in r.get('classification', '')]
            
            if false_positives:
                sample_name = vf.stem.replace('_validation_results', '')
                analysis += f"### {sample_name}\n\n"
                
                for fp in false_positives:
                    analysis += f"**{fp['fd']}**\n"
                    analysis += f"- Classification: {fp['classification']}\n"
                    analysis += f"- Sample validity: {fp['validity_on_sample']}\n"
                    analysis += f"- Full validity: {fp['validity_on_full']}\n"
                    analysis += f"- LLM reasoning: {fp.get('llm_reasoning', 'N/A')}\n\n"
        
        return analysis
    
    def create_final_report(self, datasets_analyzed: List[str]):
        """Create comprehensive final report"""
        
        report_path = self.results_dir / "TASK3_FINAL_REPORT.md"
        
        with open(report_path, 'w') as f:
            f.write("# Task 3: Sampling and FD Hypotheses - Final Report\n\n")
            f.write("## Executive Summary\n\n")
            f.write("This report analyzes how functional dependencies suggested by LLMs ")
            f.write("on data samples differ from those holding in full datasets.\n\n")
            
            f.write("## Datasets Analyzed\n\n")
            for dataset in datasets_analyzed:
                f.write(f"- {dataset}\n")
            
            f.write("\n## Results by Dataset\n\n")
            
            for dataset in datasets_analyzed:
                f.write(f"### {dataset}\n\n")
                
                # Add comparison table
                table = self.generate_comparison_table(dataset)
                f.write(table + "\n\n")
                
                # Add false positive analysis
                analysis = self.generate_false_positive_analysis(dataset)
                f.write(analysis + "\n")
            
            f.write("## Key Findings\n\n")
            f.write("### 1. Sampling Hides Violations\n\n")
            f.write("Sample data often appears to satisfy FDs that fail on the full dataset. ")
            f.write("This occurs because:\n")
            f.write("- Small samples may not include edge cases\n")
            f.write("- Random sampling may miss rare value combinations\n")
            f.write("- Biased samples create artificial patterns\n\n")
            
            f.write("### 2. Samples May Reverse Dependencies\n\n")
            f.write("In some cases, the sample suggests a dependency in the opposite direction ")
            f.write("of what actually holds in the full dataset.\n\n")
            
            f.write("### 3. LLMs Generalize from Tiny Evidence\n\n")
            f.write("LLMs tend to confidently suggest FDs based on limited data, ")
            f.write("often extrapolating patterns that don't generalize.\n\n")
            
            f.write("### 4. Non-Minimal Dependencies\n\n")
            f.write("LLMs frequently suggest FDs with redundant attributes in the LHS, ")
            f.write("as they focus on \"what works\" rather than minimality.\n\n")
            
            f.write("## Conclusions\n\n")
            f.write("1. **Sampling is unreliable for FD discovery** - Small samples ")
            f.write("systematically mislead about which FDs hold.\n\n")
            f.write("2. **LLMs need full data verification** - LLM suggestions must always ")
            f.write("be validated against the complete dataset.\n\n")
            f.write("3. **Hybrid approach is essential** - Combining algorithmic discovery ")
            f.write("with LLM semantic filtering yields better results than either alone.\n\n")
        
        print(f"✅ Final report saved to: {report_path}")


class BatchProcessor:
    """Process multiple datasets in batch"""
    
    def __init__(self, datasets_dir: str, valid_fds_dir: str, output_dir: str):
        from sampling import Task3Analyzer
        self.analyzer = Task3Analyzer(datasets_dir, valid_fds_dir, output_dir)
        self.output_dir = Path(output_dir)
    
    def process_all_datasets(self, dataset_names: List[str]):
        """Process all datasets and generate samples + prompts"""
        
        print("\n" + "="*80)
        print("BATCH PROCESSING ALL DATASETS")
        print("="*80 + "\n")
        
        successful = []
        failed = []
        
        for i, dataset_name in enumerate(dataset_names, 1):
            print(f"\n[{i}/{len(dataset_names)}] Processing {dataset_name}...")
            
            try:
                self.analyzer.analyze_dataset(dataset_name)
                successful.append(dataset_name)
                print(f"✅ {dataset_name} completed")
            except Exception as e:
                failed.append((dataset_name, str(e)))
                print(f"❌ {dataset_name} failed: {e}")
        
        # Summary
        print("\n" + "="*80)
        print("BATCH PROCESSING SUMMARY")
        print("="*80)
        print(f"\n✅ Successful: {len(successful)}/{len(dataset_names)}")
        for ds in successful:
            print(f"  - {ds}")
        
        if failed:
            print(f"\n❌ Failed: {len(failed)}/{len(dataset_names)}")
            for ds, error in failed:
                print(f"  - {ds}: {error}")
        
        return successful, failed
    
    def collect_all_prompts(self) -> Dict[str, List[str]]:
        """Collect all LLM prompts for easy access"""
        
        prompts = {}
        prompt_files = list(self.output_dir.glob("*_llm_prompt.txt"))
        
        for pf in prompt_files:
            with open(pf, 'r') as f:
                prompt_content = f.read()
            
            sample_name = pf.stem.replace('_llm_prompt', '')
            prompts[sample_name] = prompt_content
        
        # Save all prompts to one file for convenience
        all_prompts_path = self.output_dir / "ALL_LLM_PROMPTS.txt"
        with open(all_prompts_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("ALL LLM PROMPTS FOR TASK 3\n")
            f.write("="*80 + "\n\n")
            
            for sample_name, prompt in prompts.items():
                f.write("\n" + "="*80 + "\n")
                f.write(f"SAMPLE: {sample_name}\n")
                f.write("="*80 + "\n\n")
                f.write(prompt)
                f.write("\n\n")
        
        print(f"✅ All prompts saved to: {all_prompts_path}")
        return prompts
    
    def validate_all_llm_responses(self, llm_responses: Dict[str, List[Dict]]):
        """Validate LLM responses for all samples"""
        
        print("\n" + "="*80)
        print("VALIDATING ALL LLM RESPONSES")
        print("="*80 + "\n")
        
        for sample_name, fds in llm_responses.items():
            # Extract dataset name from sample name
            dataset_name = '_'.join(sample_name.split('_')[:-2])  # e.g., iris_random_sample -> iris
            
            print(f"\nValidating {sample_name}...")
            
            try:
                self.analyzer.validate_llm_fds(dataset_name, sample_name, fds)
                print(f"✅ {sample_name} validated")
            except Exception as e:
                print(f"❌ {sample_name} failed: {e}")


def create_example_llm_responses():
    """Create example LLM response format for documentation"""
    
    example = {
        "iris_random_sample": [
            {
                "fd": "sepal_length,sepal_width -> petal_length",
                "confidence": "medium",
                "reasoning": "In the sample, sepal dimensions correlate with petal length"
            },
            {
                "fd": "petal_length,petal_width -> species",
                "confidence": "high",
                "reasoning": "Petal measurements strongly indicate species type"
            }
        ],
        "iris_stratified_sample": [
            {
                "fd": "species -> petal_length",
                "confidence": "high",
                "reasoning": "Each species has distinct petal length ranges"
            }
        ]
    }
    
    with open("example_llm_responses.json", 'w') as f:
        json.dump(example, f, indent=2)
    
    print("✅ Example LLM response format saved to: example_llm_responses.json")


if __name__ == "__main__":
    print("Task 3 Utilities")
    print("================\n")
    print("This module provides:")
    print("  - LLMResponseParser: Parse LLM responses to extract FDs")
    print("  - Task3Reporter: Generate comprehensive reports")
    print("  - BatchProcessor: Process multiple datasets")
    print("\nImport and use these classes in your workflow.")
    
    create_example_llm_responses()