"""
TASK 3 - COMPLETE SETUP AND WORKFLOW
Handles dataset preparation and full Task 3 workflow

Usage:
    # First time setup (convert .data to .csv)
    python task3_complete_workflow.py --setup
    
    # Then run Task 3 workflow
    python task3_complete_workflow.py --step 1
    python task3_complete_workflow.py --step 2
    python task3_complete_workflow.py --step 3
"""

import argparse
import json
import os
from pathlib import Path
import pandas as pd

# Import the intelligent dataset preparation
from ds_preparation import DatasetPreparation

# Import Task 3 components
from sampling import Task3Analyzer
from utilities import BatchProcessor, Task3Reporter


# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    # Input: UCI dataset folders (your actual structure)
    'raw_datasets_dir': 'Datasets',  # Your folder with abalone/, iris/, etc.
    
    # Output: Prepared CSV files
    'datasets_dir': 'Datasets_CSV',  # Will create this folder for CSV files
    
    # FD files from TANE
    'valid_fds_dir': 'valid_DFS',
    
    # Task 3 results
    'output_dir': 'task3_results',
    
    # Datasets to analyze
    'datasets': [
        'iris',              # 150 rows - ✅ WORKS
        'balance+scale',     # 625 rows - ✅ FIXED!
        'abalone',           # 4,177 rows - ✅ WORKS
    ],
}


# ============================================================================
# SETUP: CONVERT .data FILES TO .csv
# ============================================================================

def setup_datasets(config):
    """
    Convert raw .data files to CSV format with intelligent column detection
    """
    print("\n" + "="*80)
    print("SETUP: PREPARING DATASETS (INTELLIGENT MODE)")
    print("="*80 + "\n")
    
    print("This will:")
    print("  🤖 Auto-detect column names from .names files")
    print("  📝 Use manual definitions when needed")
    print("  ⚙️  Generate column names as last resort")
    print(f"\nInput:  {config['raw_datasets_dir']}/")
    print(f"Output: {config['datasets_dir']}/\n")
    
    # Check if raw datasets exist
    raw_dir = Path(config['raw_datasets_dir'])
    if not raw_dir.exists():
        print(f"❌ ERROR: Raw datasets directory not found: {raw_dir}")
        print("\nExpected structure:")
        print("  Datasets/")
        print("    abalone/")
        print("      abalone.data")
        print("      abalone.names")
        print("    iris/")
        print("      iris.data")
        print("      iris.names")
        print("    ... (more datasets)")
        print("\nThis matches YOUR folder structure!")
        return False
    
    # Prepare all datasets with intelligent parsing
    prep = DatasetPreparation()
    successful, failed = prep.prepare_all_datasets(
        input_dir=config['raw_datasets_dir'],
        output_dir=config['datasets_dir']
    )
    
    print("\n✅ Dataset preparation complete!")
    print(f"\n📁 CSV files are now in: {config['datasets_dir']}/")
    print(f"✅ Successfully prepared: {len(successful)} datasets")
    
    if failed:
        print(f"⚠️  Failed to prepare: {len(failed)} datasets")
    
    print("\nNext step: Run workflow")
    print("  python task3_complete_workflow.py --step 1")
    
    return True


# ============================================================================
# STEP 0: VERIFY SETUP
# ============================================================================

def verify_setup(config):
    """
    Verify that all required files and directories exist
    """
    print("\n" + "="*80)
    print("VERIFYING SETUP")
    print("="*80 + "\n")
    
    all_good = True
    
    # Check CSV datasets
    datasets_dir = Path(config['datasets_dir'])
    print(f"Checking datasets in: {datasets_dir}/")
    
    if not datasets_dir.exists():
        print(f"  ❌ Datasets directory not found!")
        print(f"     Run: python task3_complete_workflow.py --setup")
        all_good = False
    else:
        for dataset_name in config['datasets']:
            csv_file = datasets_dir / f"{dataset_name}.csv"
            if csv_file.exists():
                df = pd.read_csv(csv_file)
                print(f"  ✅ {dataset_name}.csv ({len(df)} rows, {len(df.columns)} cols)")
            else:
                print(f"  ❌ {dataset_name}.csv NOT FOUND")
                all_good = False
    
    # Check FD files
    print(f"\nChecking FD files in: {config['valid_fds_dir']}/")
    fds_dir = Path(config['valid_fds_dir'])
    
    if not fds_dir.exists():
        print(f"  ⚠️  FD directory not found!")
        print(f"     This is OK if you'll generate FDs yourself")
        print(f"     Or create this directory and add *_fds.txt files")
    else:
        for dataset_name in config['datasets']:
            fd_file = fds_dir / f"{dataset_name}_fds.txt"
            if fd_file.exists():
                with open(fd_file, 'r') as f:
                    fds = [line for line in f if line.strip() and not line.startswith('#')]
                print(f"  ✅ {dataset_name}_fds.txt ({len(fds)} FDs)")
            else:
                print(f"  ⚠️  {dataset_name}_fds.txt not found (will work without it)")
    
    print()
    
    if all_good:
        print("✅ All checks passed! Ready to run workflow.")
        return True
    else:
        print("⚠️  Some issues found. Please fix before running workflow.")
        return False


# ============================================================================
# STEP 1: GENERATE SAMPLES AND PROMPTS
# ============================================================================

def step1_generate_samples(config):
    """
    Generate samples and LLM prompts for all datasets
    """
    print("\n" + "="*80)
    print("STEP 1: GENERATING SAMPLES AND LLM PROMPTS")
    print("="*80 + "\n")
    
    # Verify setup first
    if not verify_setup(config):
        print("\n❌ Setup verification failed. Fix issues first.")
        return
    
    processor = BatchProcessor(
        config['datasets_dir'],
        config['valid_fds_dir'],
        config['output_dir']
    )
    
    # Process all datasets
    successful, failed = processor.process_all_datasets(config['datasets'])
    
    # Collect all prompts into one file
    prompts = processor.collect_all_prompts()
    
    print("\n" + "="*80)
    print("✅ STEP 1 COMPLETE!")
    print("="*80)
    print(f"\nGenerated {len(prompts)} LLM prompts")
    print(f"\nNext steps:")
    print(f"1. Open: {config['output_dir']}/ALL_LLM_PROMPTS.txt")
    print(f"2. Copy each prompt to ChatGPT/Claude")
    print(f"3. Save LLM responses to: {config['output_dir']}/llm_responses.json")
    print(f"4. Run: python task3_complete_workflow.py --step 2")
    
    # Create template for LLM responses
    create_llm_response_template(prompts, config['output_dir'])
    
    return successful


def create_llm_response_template(prompts, output_dir):
    """Create a template JSON file for filling in LLM responses"""
    
    template = {}
    
    for sample_name in prompts.keys():
        template[sample_name] = {
            "suggested_fds": [
                {
                    "fd": "EXAMPLE: Column1,Column2 -> Column3",
                    "confidence": "high/medium/low",
                    "reasoning": "Explanation from LLM"
                }
            ],
            "notes": "Paste LLM's JSON response here, or manually fill in FDs"
        }
    
    template_path = Path(output_dir) / "llm_responses_TEMPLATE.json"
    with open(template_path, 'w') as f:
        json.dump(template, f, indent=2)
    
    print(f"\n📝 LLM response template created: {template_path}")
    print("   Fill this in with actual LLM responses, then save as llm_responses.json")


# ============================================================================
# STEP 2: VALIDATE LLM RESPONSES
# ============================================================================

def step2_validate_responses(config):
    """
    Validate LLM-suggested FDs on samples and full datasets
    """
    print("\n" + "="*80)
    print("STEP 2: VALIDATING LLM RESPONSES")
    print("="*80 + "\n")
    
    llm_responses_path = Path(config['output_dir']) / "llm_responses.json"
    
    if not llm_responses_path.exists():
        print("❌ ERROR: llm_responses.json not found!")
        print(f"   Expected location: {llm_responses_path}")
        print("\nPlease:")
        print("1. Fill in the template: llm_responses_TEMPLATE.json")
        print("2. Save it as: llm_responses.json")
        print("3. Run this step again")
        return
    
    # Load LLM responses
    with open(llm_responses_path, 'r') as f:
        llm_responses = json.load(f)
    
    print(f"Loaded LLM responses for {len(llm_responses)} samples\n")
    
    # Create analyzer
    analyzer = Task3Analyzer(
        config['datasets_dir'],
        config['valid_fds_dir'],
        config['output_dir']
    )
    
    # Validate each sample's FDs
    total_fds = 0
    for sample_name, response_data in llm_responses.items():
        if 'suggested_fds' not in response_data:
            print(f"⚠️  Skipping {sample_name}: no 'suggested_fds' field")
            continue
        
        fds = response_data['suggested_fds']
        
        # Skip template entries
        if any('EXAMPLE' in fd.get('fd', '') for fd in fds):
            print(f"⚠️  Skipping {sample_name}: still has template data")
            continue
        
        # Extract dataset name from sample name
        parts = sample_name.split('_')
        if len(parts) >= 3:
            dataset_name = '_'.join(parts[:-2])
        else:
            dataset_name = parts[0]
        
        print(f"\n{'='*80}")
        print(f"Validating: {sample_name} (dataset: {dataset_name})")
        print(f"{'='*80}")
        print(f"FDs to validate: {len(fds)}")
        
        try:
            results = analyzer.validate_llm_fds(dataset_name, sample_name, fds)
            total_fds += len(results)
            print(f"✅ Validated {len(results)} FDs")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*80)
    print("✅ STEP 2 COMPLETE!")
    print("="*80)
    print(f"\nValidated {total_fds} FDs total")
    print(f"\nValidation results saved in: {config['output_dir']}/")
    print(f"\nNext: python task3_complete_workflow.py --step 3")


# ============================================================================
# STEP 3: GENERATE REPORTS
# ============================================================================

def step3_generate_reports(config):
    """
    Generate comprehensive analysis reports
    """
    print("\n" + "="*80)
    print("STEP 3: GENERATING REPORTS")
    print("="*80 + "\n")
    
    reporter = Task3Reporter(config['output_dir'])
    
    # Create final report
    reporter.create_final_report(config['datasets'])
    
    # Generate summary statistics
    generate_summary_stats(config['output_dir'], config['datasets'])
    
    print("\n" + "="*80)
    print("✅ STEP 3 COMPLETE!")
    print("="*80)
    print(f"\nReports generated in: {config['output_dir']}/")
    print("\nKey files:")
    print(f"  - TASK3_FINAL_REPORT.md")
    print(f"  - task3_summary_statistics.txt")
    print("\n✅ TASK 3 WORKFLOW COMPLETE!")
    print("\nYou now have:")
    print("  - Sample CSV files")
    print("  - LLM prompts")
    print("  - Validation results")
    print("  - Comprehensive reports")
    print("\nReady for your presentation and written report!")


def generate_summary_stats(output_dir, datasets):
    """Generate summary statistics across all datasets"""
    
    output_path = Path(output_dir)
    
    total_samples = 0
    total_fds_suggested = 0
    total_true_positives = 0
    total_false_positives = 0
    total_not_minimal = 0
    
    dataset_stats = []
    
    for dataset in datasets:
        # Find all validation results for this dataset
        validation_files = list(output_path.glob(f"{dataset}_*_validation_results.json"))
        
        for vf in validation_files:
            total_samples += 1
            
            with open(vf, 'r') as f:
                results = json.load(f)
            
            total_fds_suggested += len(results)
            
            for r in results:
                if 'TRUE_POSITIVE' in r.get('classification', ''):
                    total_true_positives += 1
                elif 'FALSE_POSITIVE' in r.get('classification', ''):
                    total_false_positives += 1
                
                if not r.get('is_minimal', True):
                    total_not_minimal += 1
            
            sample_name = vf.stem.replace('_validation_results', '')
            dataset_stats.append({
                'sample': sample_name,
                'total_fds': len(results),
                'true_pos': sum(1 for r in results if 'TRUE_POSITIVE' in r.get('classification', '')),
                'false_pos': sum(1 for r in results if 'FALSE_POSITIVE' in r.get('classification', '')),
            })
    
    if total_fds_suggested == 0:
        print("⚠️  No validation results found. Did you run step 2?")
        return
    
    # Write summary
    summary_path = output_path / "task3_summary_statistics.txt"
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("TASK 3 SUMMARY STATISTICS\n")
        f.write("="*80 + "\n\n")
        
        f.write("OVERALL STATISTICS:\n")
        f.write(f"  Total samples analyzed: {total_samples}\n")
        f.write(f"  Total FDs suggested by LLM: {total_fds_suggested}\n")
        f.write(f"  True positives: {total_true_positives} ({total_true_positives/total_fds_suggested*100:.1f}%)\n")
        f.write(f"  False positives: {total_false_positives} ({total_false_positives/total_fds_suggested*100:.1f}%)\n")
        f.write(f"  Not minimal: {total_not_minimal} ({total_not_minimal/total_fds_suggested*100:.1f}%)\n")
        f.write("\n")
        
        f.write("PER-SAMPLE BREAKDOWN:\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Sample':<40} {'Total':>8} {'True+':>8} {'False+':>8}\n")
        f.write("-"*80 + "\n")
        
        for stat in dataset_stats:
            f.write(f"{stat['sample']:<40} {stat['total_fds']:>8} {stat['true_pos']:>8} {stat['false_pos']:>8}\n")
        
        f.write("\n")
        f.write("KEY INSIGHTS:\n")
        f.write(f"  - LLM false positive rate: {total_false_positives/total_fds_suggested*100:.1f}%\n")
        f.write(f"  - Non-minimal FD rate: {total_not_minimal/total_fds_suggested*100:.1f}%\n")
        f.write(f"  - Average FDs per sample: {total_fds_suggested/total_samples:.1f}\n")
    
    print(f"✅ Summary statistics saved: {summary_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Task 3 Complete Workflow Manager')
    parser.add_argument('--setup', action='store_true',
                       help='Setup: Convert .data files to .csv')
    parser.add_argument('--verify', action='store_true',
                       help='Verify setup before running workflow')
    parser.add_argument('--step', type=int, choices=[1, 2, 3],
                       help='Run specific step (1=samples, 2=validate, 3=reports)')
    parser.add_argument('--all', action='store_true',
                       help='Run all steps (requires manual LLM querying between steps)')
    
    args = parser.parse_args()
    
    config = CONFIG
    
    print("\n" + "="*80)
    print("TASK 3: SAMPLING AND FD HYPOTHESES - COMPLETE WORKFLOW")
    print("="*80)
    
    if args.setup:
        setup_datasets(config)
    
    elif args.verify:
        verify_setup(config)
    
    elif args.step == 1:
        step1_generate_samples(config)
    
    elif args.step == 2:
        step2_validate_responses(config)
    
    elif args.step == 3:
        step3_generate_reports(config)
    
    elif args.all:
        print("\n⚠️  Full workflow requires manual LLM querying")
        print("Running setup verification and step 1...\n")
        
        if verify_setup(config):
            step1_generate_samples(config)
            print("\n" + "="*80)
            print("⏸️  PAUSED FOR MANUAL LLM QUERYING")
            print("="*80)
            print("\nPlease:")
            print("1. Open task3_results/ALL_LLM_PROMPTS.txt")
            print("2. Query ChatGPT/Claude with each prompt")
            print("3. Fill in task3_results/llm_responses.json")
            print("4. Run: python task3_complete_workflow.py --step 2")
            print("5. Then: python task3_complete_workflow.py --step 3")
    
    else:
        parser.print_help()
        print("\n" + "="*80)
        print("QUICK START GUIDE:")
        print("="*80)
        print("\n1. First time setup (convert datasets):")
        print("   python task3_complete_workflow.py --setup")
        print("\n2. Verify everything is ready:")
        print("   python task3_complete_workflow.py --verify")
        print("\n3. Generate samples and prompts:")
        print("   python task3_complete_workflow.py --step 1")
        print("\n4. [MANUAL] Query LLM and fill in llm_responses.json")
        print("\n5. Validate LLM responses:")
        print("   python task3_complete_workflow.py --step 2")
        print("\n6. Generate final reports:")
        print("   python task3_complete_workflow.py --step 3")


if __name__ == "__main__":
    main()