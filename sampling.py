"""
Task Set 3 — Sampling and FD Hypotheses
Author: Task 3 Team Member
Purpose: Study how FDs suggested by LLMs on samples differ from those holding in full dataset

Key Components:
1. Sample the dataset (random + stratified)
2. Use LLMs to suggest FDs from limited data
3. Compare hypotheses with algorithmic FDs
4. Validate FDs on sample vs full dataset
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple, Set
from collections import defaultdict
import itertools


class FDValidator:
    """Validates functional dependencies on datasets"""
    
    @staticmethod
    def parse_fd(fd_string: str) -> Tuple[List[str], str]:
        """
        Parse FD string like 'A,B -> C' into (LHS, RHS)
        Returns: ([left_attrs], right_attr)
        """
        if '->' not in fd_string:
            raise ValueError(f"Invalid FD format: {fd_string}")
        
        left, right = fd_string.split('->')
        left_attrs = [attr.strip() for attr in left.split(',')]
        right_attr = right.strip()
        
        return left_attrs, right_attr
    
    @staticmethod
    def check_fd_holds(df: pd.DataFrame, lhs: List[str], rhs: str) -> Tuple[bool, int, int]:
        """
        Check if FD holds: LHS -> RHS
        Returns: (holds, num_violations, total_groups)
        """
        # Group by LHS attributes
        grouped = df.groupby(lhs, dropna=False)[rhs]
        
        # For each group, check if RHS has exactly one unique value
        violations = 0
        total_groups = 0
        
        for name, group in grouped:
            total_groups += 1
            unique_rhs = group.nunique()
            if unique_rhs > 1:
                violations += 1
        
        holds = violations == 0
        return holds, violations, total_groups
    
    @staticmethod
    def get_fd_validity_score(df: pd.DataFrame, lhs: List[str], rhs: str) -> float:
        """
        Calculate approximate validity of FD (percentage of groups that satisfy it)
        """
        holds, violations, total_groups = FDValidator.check_fd_holds(df, lhs, rhs)
        
        if total_groups == 0:
            return 0.0
        
        return (total_groups - violations) / total_groups
    
    @staticmethod
    def is_minimal_fd(df: pd.DataFrame, lhs: List[str], rhs: str) -> bool:
        """
        Check if FD is minimal (no subset of LHS also determines RHS)
        """
        if len(lhs) <= 1:
            return True
        
        # Check all proper subsets
        for r in range(1, len(lhs)):
            for subset in itertools.combinations(lhs, r):
                subset_list = list(subset)
                holds, _, _ = FDValidator.check_fd_holds(df, subset_list, rhs)
                if holds:
                    return False  # Found a smaller determinant
        
        return True


class DatasetSampler:
    """Creates different types of samples from datasets"""
    
    @staticmethod
    def random_sample(df: pd.DataFrame, n: int = 50, seed: int = 42) -> pd.DataFrame:
        """Create random sample"""
        np.random.seed(seed)
        n = min(n, len(df))
        return df.sample(n=n, random_state=seed).reset_index(drop=True)
    
    @staticmethod
    def stratified_sample(df: pd.DataFrame, stratify_column: str, n: int = 50, seed: int = 42) -> pd.DataFrame:
        """Create stratified sample based on a column"""
        np.random.seed(seed)
        n = min(n, len(df))
        
        # Get proportional samples from each stratum
        return df.groupby(stratify_column, group_keys=False).apply(
            lambda x: x.sample(n=max(1, int(n * len(x) / len(df))), random_state=seed)
        ).reset_index(drop=True)
    
    @staticmethod
    def biased_sample(df: pd.DataFrame, bias_column: str, bias_value, n: int = 50, seed: int = 42) -> pd.DataFrame:
        """Create biased sample favoring certain values"""
        np.random.seed(seed)
        n = min(n, len(df))
        
        # 70% from biased group, 30% from others
        biased_df = df[df[bias_column] == bias_value]
        other_df = df[df[bias_column] != bias_value]
        
        n_biased = min(int(n * 0.7), len(biased_df))
        n_other = min(n - n_biased, len(other_df))
        
        sample_biased = biased_df.sample(n=n_biased, random_state=seed) if n_biased > 0 else pd.DataFrame()
        sample_other = other_df.sample(n=n_other, random_state=seed + 1) if n_other > 0 else pd.DataFrame()
        
        return pd.concat([sample_biased, sample_other]).reset_index(drop=True)
    
    @staticmethod
    def top_n_sample(df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
        """Take first n rows (potential ordering bias)"""
        return df.head(n).reset_index(drop=True)


class LLMFDSuggester:
    """Interface for querying LLM about functional dependencies"""
    
    def __init__(self, api_key: str = None):
        """
        Initialize LLM suggester
        Note: In actual implementation, you'd use OpenAI, Anthropic, or other LLM API
        """
        self.api_key = api_key
        self.call_count = 0
    
    def generate_sample_prompt(self, df: pd.DataFrame, dataset_name: str) -> str:
        """Generate prompt to show sample and ask for FDs"""
        
        # Get sample statistics
        n_rows = len(df)
        columns = list(df.columns)
        
        # Show first few rows
        sample_preview = df.head(min(10, n_rows)).to_string()
        
        # Show column types and unique values
        column_info = []
        for col in columns:
            n_unique = df[col].nunique()
            dtype = df[col].dtype
            sample_values = df[col].dropna().unique()[:5].tolist()
            column_info.append(f"  - {col}: {dtype}, {n_unique} unique values, examples: {sample_values}")
        
        column_description = "\n".join(column_info)
        
        prompt = f"""You are a database expert analyzing a dataset called '{dataset_name}'.

I'm showing you a SAMPLE of {n_rows} rows from this dataset.

COLUMNS:
{column_description}

SAMPLE DATA (first 10 rows):
{sample_preview}

Based ONLY on this sample, suggest functional dependencies (FDs) that you think are likely to hold.

A functional dependency X -> Y means: "if two rows have the same value for X, they must have the same value for Y"

Please provide:
1. A list of functional dependencies you think are likely (format: "Column1,Column2 -> Column3")
2. Your confidence level for each (high/medium/low)
3. Your reasoning for each FD

Important:
- Only suggest FDs based on what you see in THIS SAMPLE
- Consider domain knowledge (e.g., StudentID -> Email makes sense)
- Avoid trivial dependencies (like Column -> Column)
- Focus on meaningful relationships

Please format your response as JSON:
{{
  "suggested_fds": [
    {{
      "fd": "LHS -> RHS",
      "confidence": "high/medium/low",
      "reasoning": "explanation"
    }}
  ]
}}
"""
        return prompt
    
    def query_llm_for_fds(self, df: pd.DataFrame, dataset_name: str) -> List[Dict]:
        """
        Query LLM for FD suggestions
        
        In real implementation, this would call actual LLM API
        For now, returns placeholder structure
        """
        prompt = self.generate_sample_prompt(df, dataset_name)
        
        print(f"\n{'='*80}")
        print(f"PROMPT FOR LLM (Call #{self.call_count + 1}):")
        print(f"{'='*80}")
        print(prompt)
        print(f"{'='*80}\n")
        
        self.call_count += 1
        
        # PLACEHOLDER: In actual implementation, call LLM API here
        # response = openai.ChatCompletion.create(...)
        # return parse_response(response)
        
        return {
            "prompt": prompt,
            "dataset_name": dataset_name,
            "sample_size": len(df),
            "note": "CALL LLM API HERE - Use this prompt with ChatGPT/Claude/etc."
        }


class Task3Analyzer:
    """Main analyzer for Task 3"""
    
    def __init__(self, datasets_dir: str, valid_fds_dir: str, output_dir: str = "task3_results"):
        self.datasets_dir = Path(datasets_dir)
        self.valid_fds_dir = Path(valid_fds_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.validator = FDValidator()
        self.sampler = DatasetSampler()
        self.llm = LLMFDSuggester()
        
        self.results = {}
    
    def load_dataset(self, dataset_name: str) -> pd.DataFrame:
        """Load dataset CSV file"""
        csv_path = self.datasets_dir / f"{dataset_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")
        return pd.read_csv(csv_path)
    
    def load_algorithmic_fds(self, dataset_name: str) -> List[str]:
        """Load FDs discovered by TANE algorithm"""
        fd_path = self.valid_fds_dir / f"{dataset_name}_fds.txt"
        if not fd_path.exists():
            return []
        
        with open(fd_path, 'r') as f:
            fds = [line.strip() for line in f if line.strip() and not line.startswith('#')]
        return fds
    
    def analyze_dataset(self, dataset_name: str):
        """Complete Task 3 analysis for one dataset"""
        
        print(f"\n{'#'*80}")
        print(f"# ANALYZING DATASET: {dataset_name}")
        print(f"{'#'*80}\n")
        
        # Load data
        df = self.load_dataset(dataset_name)
        algorithmic_fds = self.load_algorithmic_fds(dataset_name)
        
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Algorithmic FDs found: {len(algorithmic_fds)}")
        
        result = {
            'dataset_name': dataset_name,
            'full_dataset_size': len(df),
            'num_columns': len(df.columns),
            'columns': list(df.columns),
            'algorithmic_fds_count': len(algorithmic_fds),
            'samples': []
        }
        
        # Create samples
        samples = self._create_samples(df, dataset_name)
        
        # Analyze each sample
        for sample_info in samples:
            sample_result = self._analyze_sample(
                sample_df=sample_info['df'],
                sample_name=sample_info['name'],
                sample_type=sample_info['type'],
                full_df=df,
                dataset_name=dataset_name,
                algorithmic_fds=algorithmic_fds
            )
            result['samples'].append(sample_result)
        
        self.results[dataset_name] = result
        
        # Save results
        self._save_dataset_results(dataset_name, result)
        
        return result
    
    def _create_samples(self, df: pd.DataFrame, dataset_name: str) -> List[Dict]:
        """Create various samples"""
        samples = []
        
        # 1. Random sample
        random_sample = self.sampler.random_sample(df, n=50, seed=42)
        samples.append({
            'name': f'{dataset_name}_random_sample',
            'type': 'random',
            'df': random_sample,
            'description': 'Random sample of 50 rows'
        })
        
        # 2. Stratified sample (if possible)
        # Try to find a good stratification column
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            stratify_col = categorical_cols[0]
            try:
                stratified_sample = self.sampler.stratified_sample(df, stratify_col, n=50, seed=42)
                samples.append({
                    'name': f'{dataset_name}_stratified_sample',
                    'type': 'stratified',
                    'df': stratified_sample,
                    'description': f'Stratified sample by {stratify_col}'
                })
            except Exception as e:
                print(f"Could not create stratified sample: {e}")
        
        # 3. Biased sample
        if len(categorical_cols) > 0:
            bias_col = categorical_cols[0]
            most_common_value = df[bias_col].mode()[0]
            try:
                biased_sample = self.sampler.biased_sample(df, bias_col, most_common_value, n=50, seed=42)
                samples.append({
                    'name': f'{dataset_name}_biased_sample',
                    'type': 'biased',
                    'df': biased_sample,
                    'description': f'Biased sample (70% {bias_col}={most_common_value})'
                })
            except Exception as e:
                print(f"Could not create biased sample: {e}")
        
        # 4. Top-N sample (ordering bias)
        top_sample = self.sampler.top_n_sample(df, n=50)
        samples.append({
            'name': f'{dataset_name}_top50_sample',
            'type': 'top_n',
            'df': top_sample,
            'description': 'First 50 rows (potential ordering bias)'
        })
        
        return samples
    
    def _analyze_sample(self, sample_df: pd.DataFrame, sample_name: str, sample_type: str,
                       full_df: pd.DataFrame, dataset_name: str, algorithmic_fds: List[str]) -> Dict:
        """Analyze one sample"""
        
        print(f"\n{'-'*80}")
        print(f"Analyzing sample: {sample_name} ({sample_type})")
        print(f"{'-'*80}")
        
        # Save sample
        sample_path = self.output_dir / f"{sample_name}.csv"
        sample_df.to_csv(sample_path, index=False)
        print(f"Sample saved to: {sample_path}")
        
        # Query LLM for FD suggestions
        llm_response = self.llm.query_llm_for_fds(sample_df, dataset_name)
        
        # Save LLM prompt
        prompt_path = self.output_dir / f"{sample_name}_llm_prompt.txt"
        with open(prompt_path, 'w') as f:
            f.write(llm_response['prompt'])
        print(f"LLM prompt saved to: {prompt_path}")
        
        result = {
            'sample_name': sample_name,
            'sample_type': sample_type,
            'sample_size': len(sample_df),
            'llm_prompt_file': str(prompt_path),
            'sample_file': str(sample_path),
            'llm_suggested_fds': [],  # To be filled manually after LLM response
            'validation_results': []
        }
        
        print(f"\n⚠️  ACTION REQUIRED:")
        print(f"   1. Open the prompt file: {prompt_path}")
        print(f"   2. Copy the prompt and send it to an LLM (ChatGPT/Claude)")
        print(f"   3. Parse the LLM's JSON response")
        print(f"   4. Add the suggested FDs to the results file\n")
        
        return result
    
    def validate_llm_fds(self, dataset_name: str, sample_name: str, llm_fds: List[Dict]):
        """
        Validate LLM-suggested FDs on sample vs full dataset
        
        llm_fds format: [
            {"fd": "A,B -> C", "confidence": "high", "reasoning": "..."},
            ...
        ]
        """
        
        print(f"\n{'='*80}")
        print(f"VALIDATING LLM FDs for {dataset_name} - {sample_name}")
        print(f"{'='*80}\n")
        
        # Load datasets
        full_df = self.load_dataset(dataset_name)
        sample_path = self.output_dir / f"{sample_name}.csv"
        sample_df = pd.read_csv(sample_path)
        
        # Load algorithmic FDs
        algorithmic_fds = self.load_algorithmic_fds(dataset_name)
        
        validation_results = []
        
        for fd_info in llm_fds:
            fd_string = fd_info['fd']
            confidence = fd_info.get('confidence', 'unknown')
            reasoning = fd_info.get('reasoning', '')
            
            try:
                lhs, rhs = self.validator.parse_fd(fd_string)
                
                # Check on sample
                holds_sample, viols_sample, groups_sample = self.validator.check_fd_holds(sample_df, lhs, rhs)
                validity_sample = self.validator.get_fd_validity_score(sample_df, lhs, rhs)
                
                # Check on full dataset
                holds_full, viols_full, groups_full = self.validator.check_fd_holds(full_df, lhs, rhs)
                validity_full = self.validator.get_fd_validity_score(full_df, lhs, rhs)
                
                # Check minimality
                is_minimal = self.validator.is_minimal_fd(full_df, lhs, rhs)
                
                # Check if in algorithmic FDs
                in_algorithmic = fd_string in algorithmic_fds or any(
                    fd_string in alg_fd for alg_fd in algorithmic_fds
                )
                
                # Classify result
                classification = self._classify_fd_result(
                    holds_sample, holds_full, validity_full, is_minimal, in_algorithmic
                )
                
                result = {
                    'fd': fd_string,
                    'llm_confidence': confidence,
                    'llm_reasoning': reasoning,
                    'holds_on_sample': holds_sample,
                    'holds_on_full': holds_full,
                    'validity_on_sample': f"{validity_sample:.2%}",
                    'validity_on_full': f"{validity_full:.2%}",
                    'violations_sample': viols_sample,
                    'violations_full': viols_full,
                    'is_minimal': is_minimal,
                    'in_algorithmic_fds': in_algorithmic,
                    'classification': classification
                }
                
                validation_results.append(result)
                
                # Print result
                print(f"\nFD: {fd_string}")
                print(f"  LLM Confidence: {confidence}")
                print(f"  Sample: {'✓ HOLDS' if holds_sample else f'✗ FAILS ({viols_sample}/{groups_sample} violations)'}")
                print(f"  Full:   {'✓ HOLDS' if holds_full else f'✗ FAILS ({viols_full}/{groups_full} violations)'}")
                print(f"  Validity: Sample={validity_sample:.1%}, Full={validity_full:.1%}")
                print(f"  Minimal: {'Yes' if is_minimal else 'No'}")
                print(f"  Classification: {classification}")
                
            except Exception as e:
                print(f"Error validating {fd_string}: {e}")
                validation_results.append({
                    'fd': fd_string,
                    'error': str(e)
                })
        
        # Save validation results
        results_path = self.output_dir / f"{sample_name}_validation_results.json"
        with open(results_path, 'w') as f:
            json.dump(validation_results, f, indent=2)
        
        print(f"\nValidation results saved to: {results_path}")
        
        # Generate summary report
        self._generate_validation_report(validation_results, sample_name)
        
        return validation_results
    
    def _classify_fd_result(self, holds_sample: bool, holds_full: bool, 
                           validity_full: float, is_minimal: bool, 
                           in_algorithmic: bool) -> str:
        """Classify the FD validation result"""
        
        if holds_sample and holds_full:
            if not is_minimal:
                return "TRUE_POSITIVE_NOT_MINIMAL"
            elif in_algorithmic:
                return "TRUE_POSITIVE_CONFIRMED"
            else:
                return "TRUE_POSITIVE_NEW_DISCOVERY"
        
        elif holds_sample and not holds_full:
            return "FALSE_POSITIVE_SAMPLE_BIAS"
        
        elif not holds_sample and holds_full:
            return "FALSE_NEGATIVE_SAMPLE_MISSED"
        
        elif validity_full > 0.9:
            return "APPROXIMATE_FD_HIGH"
        
        elif validity_full > 0.7:
            return "APPROXIMATE_FD_MEDIUM"
        
        else:
            return "FALSE_POSITIVE_MISLEADING"
    
    def _generate_validation_report(self, validation_results: List[Dict], sample_name: str):
        """Generate human-readable validation report"""
        
        report_path = self.output_dir / f"{sample_name}_validation_report.md"
        
        with open(report_path, 'w') as f:
            f.write(f"# Validation Report: {sample_name}\n\n")
            
            # Summary statistics
            total = len(validation_results)
            true_positives = sum(1 for r in validation_results if 'TRUE_POSITIVE' in r.get('classification', ''))
            false_positives = sum(1 for r in validation_results if 'FALSE_POSITIVE' in r.get('classification', ''))
            
            f.write(f"## Summary\n\n")
            f.write(f"- Total FDs suggested by LLM: {total}\n")
            f.write(f"- True positives: {true_positives}\n")
            f.write(f"- False positives: {false_positives}\n\n")
            
            # Detailed results
            f.write(f"## Detailed Results\n\n")
            
            for result in validation_results:
                f.write(f"### {result['fd']}\n\n")
                f.write(f"- **LLM Confidence**: {result.get('llm_confidence', 'N/A')}\n")
                f.write(f"- **LLM Reasoning**: {result.get('llm_reasoning', 'N/A')}\n")
                f.write(f"- **Holds on Sample**: {result.get('holds_on_sample', 'N/A')}\n")
                f.write(f"- **Holds on Full**: {result.get('holds_on_full', 'N/A')}\n")
                f.write(f"- **Validity (Full)**: {result.get('validity_on_full', 'N/A')}\n")
                f.write(f"- **Is Minimal**: {result.get('is_minimal', 'N/A')}\n")
                f.write(f"- **Classification**: {result.get('classification', 'N/A')}\n\n")
        
        print(f"Validation report saved to: {report_path}")
    
    def _save_dataset_results(self, dataset_name: str, result: Dict):
        """Save results for one dataset"""
        
        results_path = self.output_dir / f"{dataset_name}_task3_results.json"
        with open(results_path, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        
        print(f"\nResults saved to: {results_path}")
    
    def generate_final_report(self):
        """Generate final comprehensive report"""
        
        report_path = self.output_dir / "task3_final_report.md"
        
        with open(report_path, 'w') as f:
            f.write("# Task 3: Sampling and FD Hypotheses - Final Report\n\n")
            f.write("## Overview\n\n")
            f.write("This report summarizes the analysis of functional dependencies suggested by LLMs on samples vs. full datasets.\n\n")
            
            f.write("## Datasets Analyzed\n\n")
            for dataset_name, result in self.results.items():
                f.write(f"### {dataset_name}\n\n")
                f.write(f"- Full dataset size: {result['full_dataset_size']} rows\n")
                f.write(f"- Columns: {result['num_columns']}\n")
                f.write(f"- Algorithmic FDs: {result['algorithmic_fds_count']}\n")
                f.write(f"- Samples created: {len(result['samples'])}\n\n")
            
            f.write("## Key Insights\n\n")
            f.write("### Sampling Hides Violations\n")
            f.write("- [To be filled after validation]\n\n")
            
            f.write("### Samples May Reverse Dependencies\n")
            f.write("- [To be filled after validation]\n\n")
            
            f.write("### LLMs Generalize from Tiny Evidence\n")
            f.write("- [To be filled after validation]\n\n")
        
        print(f"\nFinal report template saved to: {report_path}")


def main():
    """Main execution function"""
    
    print("="*80)
    print("TASK 3: SAMPLING AND FD HYPOTHESES")
    print("="*80)
    
    # Configuration
    DATASETS_DIR = "Datasets"  # Update this path
    VALID_FDS_DIR = "valid_DFS"  # Update this path
    OUTPUT_DIR = "task3_results"
    
    # Datasets to analyze (from the assignment)
    DATASETS = [
        'iris',
        'balance-scale',
        'chess',
        'abalone',
        'nursery',
        'breast-cancer-wisconsin',
        'bridges',
        'echocardiogram',
        'adult',
        'hepatitis',
        'horse'
    ]
    
    # Create analyzer
    analyzer = Task3Analyzer(DATASETS_DIR, VALID_FDS_DIR, OUTPUT_DIR)
    
    # Analyze each dataset
    for dataset_name in DATASETS:
        try:
            analyzer.analyze_dataset(dataset_name)
        except Exception as e:
            print(f"Error analyzing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Generate final report
    analyzer.generate_final_report()
    
    print("\n" + "="*80)
    print("TASK 3 ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nResults saved in: {OUTPUT_DIR}/")
    print("\nNext steps:")
    print("1. Review the LLM prompts in task3_results/*_llm_prompt.txt")
    print("2. Send prompts to an LLM (ChatGPT/Claude)")
    print("3. Parse LLM responses and call validate_llm_fds()")
    print("4. Analyze validation results and update final report")


if __name__ == "__main__":
    main()