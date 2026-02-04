"""
Task 3 Demo - How to Use the Analyzer
Shows complete workflow from sampling to validation
"""

from task3_sampling_fd_discovery import Task3Analyzer, FDValidator
import json

# ============================================================================
# STEP 1: INITIAL ANALYSIS - Generate samples and LLM prompts
# ============================================================================

def step1_generate_samples():
    """Run initial analysis to create samples and generate LLM prompts"""
    
    print("\n" + "="*80)
    print("STEP 1: GENERATING SAMPLES AND LLM PROMPTS")
    print("="*80 + "\n")
    
    analyzer = Task3Analyzer(
        datasets_dir="Datasets",
        valid_fds_dir="valid_DFS",
        output_dir="task3_results"
    )
    
    # Analyze a few datasets (start with smaller ones)
    datasets_to_analyze = ['iris', 'balance-scale', 'abalone']
    
    for dataset_name in datasets_to_analyze:
        print(f"\n{'#'*80}")
        print(f"Processing: {dataset_name}")
        print(f"{'#'*80}\n")
        
        try:
            analyzer.analyze_dataset(dataset_name)
        except Exception as e:
            print(f"❌ Error with {dataset_name}: {e}")
            continue
    
    print("\n✅ STEP 1 COMPLETE!")
    print("\nWhat was generated:")
    print("  - Sample CSV files in task3_results/")
    print("  - LLM prompt files (*_llm_prompt.txt)")
    print("\nNext: Copy prompts to ChatGPT/Claude and get FD suggestions")


# ============================================================================
# STEP 2: VALIDATE LLM SUGGESTIONS
# ============================================================================

def step2_validate_llm_fds():
    """Validate FDs suggested by LLM"""
    
    print("\n" + "="*80)
    print("STEP 2: VALIDATING LLM-SUGGESTED FDs")
    print("="*80 + "\n")
    
    analyzer = Task3Analyzer(
        datasets_dir="Datasets",
        valid_fds_dir="valid_DFS",
        output_dir="task3_results"
    )
    
    # Example: LLM suggested these FDs for iris dataset random sample
    # (You would get these from actually querying the LLM)
    
    iris_llm_fds = [
        {
            "fd": "sepal_length,sepal_width -> petal_length",
            "confidence": "medium",
            "reasoning": "In the sample, similar sepal dimensions tend to have similar petal lengths"
        },
        {
            "fd": "petal_length,petal_width -> species",
            "confidence": "high",
            "reasoning": "Petal dimensions appear to be strong indicators of species"
        },
        {
            "fd": "species -> petal_length",
            "confidence": "medium",
            "reasoning": "Each species seems to have consistent petal measurements"
        }
    ]
    
    # Validate these FDs
    results = analyzer.validate_llm_fds(
        dataset_name='iris',
        sample_name='iris_random_sample',
        llm_fds=iris_llm_fds
    )
    
    print("\n✅ STEP 2 COMPLETE!")
    print("\nValidation results saved to:")
    print("  - task3_results/iris_random_sample_validation_results.json")
    print("  - task3_results/iris_random_sample_validation_report.md")


# ============================================================================
# STEP 3: ANALYZE RESULTS
# ============================================================================

def step3_analyze_results():
    """Analyze and interpret validation results"""
    
    print("\n" + "="*80)
    print("STEP 3: ANALYZING RESULTS")
    print("="*80 + "\n")
    
    # Load validation results
    results_file = "task3_results/iris_random_sample_validation_results.json"
    
    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
    except FileNotFoundError:
        print(f"❌ Results file not found: {results_file}")
        print("Run step 2 first!")
        return
    
    print(f"Loaded {len(results)} validated FDs\n")
    
    # Categorize results
    false_positives = []
    true_positives = []
    not_minimal = []
    
    for result in results:
        classification = result.get('classification', '')
        
        if 'FALSE_POSITIVE' in classification:
            false_positives.append(result)
        elif 'TRUE_POSITIVE' in classification:
            true_positives.append(result)
        
        if not result.get('is_minimal', True):
            not_minimal.append(result)
    
    # Print analysis
    print("📊 ANALYSIS SUMMARY\n")
    
    print(f"True Positives: {len(true_positives)}")
    for r in true_positives:
        print(f"  ✓ {r['fd']} - {r['classification']}")
    
    print(f"\nFalse Positives: {len(false_positives)}")
    for r in false_positives:
        print(f"  ✗ {r['fd']} - {r['classification']}")
        print(f"    Sample: {r['holds_on_sample']}, Full: {r['holds_on_full']}")
    
    print(f"\nNot Minimal: {len(not_minimal)}")
    for r in not_minimal:
        print(f"  ⚠ {r['fd']}")
    
    print("\n" + "="*80)
    print("KEY INSIGHTS")
    print("="*80 + "\n")
    
    if false_positives:
        print("🔍 Sampling Hides Violations:")
        print("   These FDs held in the sample but failed on full dataset")
        for r in false_positives[:2]:  # Show first 2
            print(f"   - {r['fd']}: {r['validity_on_full']} validity on full dataset")
    
    if not_minimal:
        print("\n🔍 LLMs Suggest Non-Minimal FDs:")
        print("   These FDs work but have redundant attributes")
        for r in not_minimal[:2]:
            print(f"   - {r['fd']}")


# ============================================================================
# STEP 4: COMPARE DIFFERENT SAMPLES
# ============================================================================

def step4_compare_samples():
    """Compare results across different sample types"""
    
    print("\n" + "="*80)
    print("STEP 4: COMPARING DIFFERENT SAMPLE TYPES")
    print("="*80 + "\n")
    
    analyzer = Task3Analyzer(
        datasets_dir="Datasets",
        valid_fds_dir="valid_DFS",
        output_dir="task3_results"
    )
    
    # Same LLM FDs tested on different samples
    test_fds = [
        {
            "fd": "petal_length,petal_width -> species",
            "confidence": "high",
            "reasoning": "Strong correlation in sample"
        }
    ]
    
    sample_types = [
        'iris_random_sample',
        'iris_stratified_sample',
        'iris_biased_sample',
        'iris_top50_sample'
    ]
    
    print("Testing same FD across different sample types:\n")
    
    comparison_results = {}
    
    for sample_name in sample_types:
        try:
            results = analyzer.validate_llm_fds('iris', sample_name, test_fds)
            
            if results:
                r = results[0]
                comparison_results[sample_name] = {
                    'holds_sample': r['holds_on_sample'],
                    'holds_full': r['holds_on_full'],
                    'validity_full': r['validity_on_full']
                }
                
                print(f"{sample_name}:")
                print(f"  Sample: {r['holds_on_sample']}")
                print(f"  Full: {r['holds_on_full']}")
                print(f"  Validity: {r['validity_on_full']}\n")
        except Exception as e:
            print(f"  ❌ Error: {e}\n")
    
    print("💡 INSIGHT:")
    print("   Different sampling strategies can lead to different FD suggestions!")


# ============================================================================
# STEP 5: MANUAL FD TESTING
# ============================================================================

def step5_manual_testing():
    """Manually test specific FDs"""
    
    print("\n" + "="*80)
    print("STEP 5: MANUAL FD TESTING")
    print("="*80 + "\n")
    
    import pandas as pd
    
    # Load a dataset
    df = pd.read_csv("Datasets/iris.csv")
    
    validator = FDValidator()
    
    # Test some hypothetical FDs
    test_cases = [
        (["sepal_length"], "sepal_width"),
        (["species"], "petal_length"),
        (["petal_length", "petal_width"], "species"),
    ]
    
    print("Testing FDs manually:\n")
    
    for lhs, rhs in test_cases:
        holds, violations, total_groups = validator.check_fd_holds(df, lhs, rhs)
        validity = validator.get_fd_validity_score(df, lhs, rhs)
        is_minimal = validator.is_minimal_fd(df, lhs, rhs)
        
        fd_str = f"{','.join(lhs)} -> {rhs}"
        print(f"\n{fd_str}:")
        print(f"  Holds: {holds}")
        print(f"  Violations: {violations}/{total_groups}")
        print(f"  Validity: {validity:.1%}")
        print(f"  Minimal: {is_minimal}")


# ============================================================================
# MAIN DEMO
# ============================================================================

def main():
    """Run complete demo"""
    
    print("\n" + "="*100)
    print(" "*30 + "TASK 3 COMPLETE DEMO")
    print("="*100 + "\n")
    
    print("This demo shows the complete Task 3 workflow:\n")
    print("1. Generate samples and LLM prompts")
    print("2. Validate LLM-suggested FDs")
    print("3. Analyze results")
    print("4. Compare different samples")
    print("5. Manual FD testing")
    print("\n" + "="*100 + "\n")
    
    # Uncomment the steps you want to run:
    
    # step1_generate_samples()      # Creates samples and prompts
    # step2_validate_llm_fds()      # Validates LLM suggestions
    # step3_analyze_results()       # Analyzes validation results
    # step4_compare_samples()       # Compares sample types
    # step5_manual_testing()        # Manual FD testing
    
    print("\n" + "="*100)
    print("TO RUN THE DEMO:")
    print("="*100)
    print("""
1. Make sure your Datasets/ and valid_DFS/ folders are in place
2. Uncomment the step functions you want to run in main()
3. Run: python task3_demo.py

Recommended order:
  - First run step1 to generate samples
  - Copy LLM prompts from task3_results/*_llm_prompt.txt
  - Send to ChatGPT/Claude to get FD suggestions
  - Update step2 with actual LLM responses
  - Run step2 to validate
  - Run step3-5 to analyze
""")


if __name__ == "__main__":
    main()