"""
Intelligent Dataset Preparation for Task 3
Automatically extracts column names from .names files
"""

import pandas as pd
from pathlib import Path
import re
from typing import List, Optional, Tuple


class NamesFileParser:
    """Parse .names files to extract column information"""
    
    @staticmethod
    def parse_iris_format(names_file: Path) -> List[str]:
        """Parse iris-style .names file"""
        with open(names_file, 'r') as f:
            content = f.read()
        
        # Look for "Attribute Information:" section
        if 'Attribute Information:' in content:
            lines = content.split('Attribute Information:')[1].split('\n')
            columns = []
            for line in lines[:10]:  # Check first 10 lines after
                # Match patterns like "1. sepal length in cm"
                match = re.search(r'\d+\.\s+([a-z\s]+(?:length|width|height|class))', line, re.IGNORECASE)
                if match:
                    col_name = match.group(1).strip()
                    col_name = col_name.replace(' ', '_').lower()
                    columns.append(col_name)
            
            if columns:
                return columns
        
        # Default iris columns
        return ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
    
    @staticmethod
    def parse_balance_scale_format(names_file: Path) -> List[str]:
        """Parse balance-scale .names file"""
        # Known from the file: Class, Left-Weight, Left-Distance, Right-Weight, Right-Distance
        return ['class', 'left_weight', 'left_distance', 'right_weight', 'right_distance']
    
    @staticmethod
    def parse_adult_format(names_file: Path) -> List[str]:
        """Parse adult .names file"""
        with open(names_file, 'r') as f:
            content = f.read()
        
        # Adult format lists attributes with their values
        columns = []
        for line in content.split('\n'):
            # Match patterns like "age: continuous." or "workclass: Private, ..."
            match = re.search(r'^([a-z-]+):\s', line)
            if match:
                col_name = match.group(1).replace('-', '_')
                columns.append(col_name)
        
        if columns:
            return columns
        
        # Default adult columns
        return ['age', 'workclass', 'fnlwgt', 'education', 'education_num',
                'marital_status', 'occupation', 'relationship', 'race', 'sex',
                'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income']
    
    @staticmethod
    def parse_nursery_format(names_file: Path) -> List[str]:
        """Parse nursery .names file"""
        # From the file: parents, has_nurs, form, children, housing, finance, social, health, class
        return ['parents', 'has_nurs', 'form', 'children', 'housing', 'finance',
                'social', 'health', 'class']
    
    @staticmethod
    def parse_generic(names_file: Path, num_columns: int = None) -> List[str]:
        """Generic parser - tries to extract column names from various formats"""
        with open(names_file, 'r', encoding='latin-1') as f:
            content = f.read()
        
        columns = []
        
        # Try to find attribute listings
        patterns = [
            r'\d+\.\s+([A-Za-z_-]+)\s*:',  # "1. attribute_name:"
            r'\d+\)\s+([A-Za-z_-]+)',       # "1) attribute_name"
            r'^([a-z_-]+):\s',              # "attribute_name: values"
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, content, re.MULTILINE | re.IGNORECASE)
            if matches:
                columns = [m.strip().replace('-', '_').replace(' ', '_').lower() 
                          for m in matches]
                if columns:
                    break
        
        # If we found columns and know expected count, validate
        if num_columns and len(columns) != num_columns:
            return None
        
        return columns if columns else None


class DatasetPreparation:
    """Prepare datasets from .data files with automatic column detection"""
    
    # Manual definitions as fallback
    MANUAL_COLUMNS = {
        'abalone': ['sex', 'length', 'diameter', 'height', 'whole_weight', 
                    'shucked_weight', 'viscera_weight', 'shell_weight', 'rings'],
        
        'iris': ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class'],
        
        'balance-scale': ['class', 'left_weight', 'left_distance', 'right_weight', 'right_distance'],
        'balance+scale': ['class', 'left_weight', 'left_distance', 'right_weight', 'right_distance'],  # Handle + version
        
        'adult': ['age', 'workclass', 'fnlwgt', 'education', 'education_num',
                  'marital_status', 'occupation', 'relationship', 'race', 'sex',
                  'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income'],
        
        'breast-cancer-wisconsin': ['id', 'clump_thickness', 'uniformity_cell_size', 
                                    'uniformity_cell_shape', 'marginal_adhesion',
                                    'single_epithelial_cell_size', 'bare_nuclei', 
                                    'bland_chromatin', 'normal_nucleoli', 'mitoses', 'class'],
        
        'bridges': ['identif', 'river', 'location', 'erected', 'purpose', 'length', 
                    'lanes', 'clear_g', 't_or_d', 'material', 'span', 'rel_l', 'type'],
        
        'kr-vs-kp': ['white_king_file', 'white_king_rank', 'white_rook_file', 
                     'white_rook_rank', 'black_king_file', 'black_king_rank', 'class'],
        
        'echocardiogram': ['survival', 'alive_at_1', 'age', 'pericardial_effusion',
                          'fractional_shortening', 'epss', 'lvdd', 'wall_motion_score',
                          'wall_motion_index', 'mult', 'name', 'group', 'alive'],
        
        'nursery': ['parents', 'has_nurs', 'form', 'children', 'housing', 'finance',
                    'social', 'health', 'class'],
        
        'letter-recognition': ['letter'] + [f'x{i}' for i in range(1, 17)],
    }
    
    def __init__(self):
        self.parser = NamesFileParser()
    
    def get_columns(self, dataset_name: str, dataset_folder: Path) -> Tuple[List[str], str]:
        """
        Get column names for a dataset
        Returns: (column_names, source)
        source can be: 'auto_parsed', 'manual', 'generated'
        """
        
        # PRIORITY FIX: Use manual definitions for known problematic datasets
        problematic_datasets = ['abalone', 'balance+scale', 'echocardiogram']
        if dataset_name in problematic_datasets and dataset_name in self.MANUAL_COLUMNS:
            return self.MANUAL_COLUMNS[dataset_name], 'manual'
        
        # Try to parse .names file if it exists
        names_file = dataset_folder / f"{dataset_name}.names"
        
        if names_file.exists():
            # Try specific parsers based on dataset name
            if dataset_name == 'iris':
                cols = self.parser.parse_iris_format(names_file)
                if cols:
                    return cols, 'auto_parsed'
            
            elif dataset_name == 'balance-scale':
                cols = self.parser.parse_balance_scale_format(names_file)
                return cols, 'auto_parsed'
            
            elif dataset_name == 'adult':
                cols = self.parser.parse_adult_format(names_file)
                if cols:
                    return cols, 'auto_parsed'
            
            elif dataset_name == 'nursery':
                cols = self.parser.parse_nursery_format(names_file)
                return cols, 'auto_parsed'
            
            # Try generic parser
            cols = self.parser.parse_generic(names_file)
            if cols:
                return cols, 'auto_parsed'
        
        # Use manual definitions
        if dataset_name in self.MANUAL_COLUMNS:
            return self.MANUAL_COLUMNS[dataset_name], 'manual'
        
        # Last resort: generate column names
        data_file = dataset_folder / f"{dataset_name}.data"
        if data_file.exists():
            # Read first line to count columns
            df_temp = pd.read_csv(data_file, nrows=1, header=None)
            num_cols = len(df_temp.columns)
            return [f'col{i}' for i in range(num_cols)], 'generated'
        
        return None, 'failed'
    
    def prepare_dataset(self, dataset_name: str, input_dir: Path, output_dir: Path) -> bool:
        """
        Convert .data file to .csv with proper column names
        
        Args:
            dataset_name: Name of the dataset (e.g., 'abalone')
            input_dir: Directory containing dataset folders
            output_dir: Directory to save CSV files
        
        Returns:
            True if successful, False otherwise
        """
        
        input_folder = input_dir / dataset_name
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Find .data file - handle folder/file name mismatches
        data_file = input_folder / f"{dataset_name}.data"
        
        # If not found, try with - instead of + (e.g., balance+scale folder has balance-scale.data)
        if not data_file.exists() and '+' in dataset_name:
            alt_name = dataset_name.replace('+', '-')
            data_file = input_folder / f"{alt_name}.data"
        
        # If still not found, try with _ instead of +
        if not data_file.exists() and ('+' in dataset_name or '-' in dataset_name):
            alt_name = dataset_name.replace('+', '_').replace('-', '_')
            data_file = input_folder / f"{alt_name}.data"
        
        if not data_file.exists():
            print(f"❌ Data file not found: {data_file}")
            return False
        
        # Get column names
        columns, source = self.get_columns(dataset_name, input_folder)
        
        if columns is None:
            print(f"❌ Could not determine columns for {dataset_name}")
            return False
        
        # Read data
        try:
            df = pd.read_csv(data_file, header=None, names=columns, skipinitialspace=True)
        except Exception as e:
            print(f"❌ Error reading {data_file}: {e}")
            return False
        
        # Save as CSV
        output_csv = output_dir / f"{dataset_name}.csv"
        df.to_csv(output_csv, index=False)
        
        source_emoji = {
            'auto_parsed': '🤖',
            'manual': '📝',
            'generated': '⚙️'
        }
        
        print(f"✅ {dataset_name}: {len(df)} rows, {len(df.columns)} cols "
              f"{source_emoji.get(source, '?')} ({source}) -> {output_csv.name}")
        
        # Show first few column names
        col_preview = ', '.join(columns[:5])
        if len(columns) > 5:
            col_preview += ', ...'
        print(f"   Columns: {col_preview}")
        
        return True
    
    def prepare_all_datasets(self, input_dir: str = "Datasets_Raw", 
                            output_dir: str = "Datasets") -> Tuple[List[str], List[str]]:
        """
        Prepare all datasets found in input_dir
        
        Returns:
            (successful_datasets, failed_datasets)
        """
        
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        print("="*80)
        print("INTELLIGENT DATASET PREPARATION FOR TASK 3")
        print("="*80 + "\n")
        
        if not input_path.exists():
            print(f"❌ ERROR: Input directory not found: {input_path}")
            print("\nExpected structure:")
            print(f"  {input_dir}/")
            print("    abalone/")
            print("      abalone.data")
            print("      abalone.names")
            print("    iris/")
            print("      iris.data")
            print("      iris.names")
            return [], []
        
        # Find all dataset folders
        dataset_folders = [d for d in input_path.iterdir() if d.is_dir()]
        
        print(f"Found {len(dataset_folders)} dataset folders in {input_dir}/\n")
        
        successful = []
        failed = []
        
        for folder in sorted(dataset_folders):
            dataset_name = folder.name
            
            try:
                if self.prepare_dataset(dataset_name, input_path, output_path):
                    successful.append(dataset_name)
                else:
                    failed.append(dataset_name)
            except Exception as e:
                print(f"❌ Error with {dataset_name}: {e}")
                failed.append(dataset_name)
            
            print()  # Blank line between datasets
        
        # Summary
        print("="*80)
        print("PREPARATION SUMMARY")
        print("="*80)
        print(f"\n✅ Successful: {len(successful)}/{len(dataset_folders)}")
        for ds in successful:
            print(f"  - {ds}")
        
        if failed:
            print(f"\n❌ Failed: {len(failed)}/{len(dataset_folders)}")
            for ds in failed:
                print(f"  - {ds}")
        
        print(f"\n📁 CSV files saved in: {output_dir}/")
        print("🚀 Ready to use with Task 3 workflow!")
        
        return successful, failed


def quick_dataset_info(csv_path: str):
    """Display quick info about a CSV dataset"""
    df = pd.read_csv(csv_path)
    
    print(f"\n📊 Dataset: {Path(csv_path).name}")
    print(f"   Rows: {len(df):,}")
    print(f"   Columns: {len(df.columns)}")
    print(f"\n   Column names:")
    for i, col in enumerate(df.columns, 1):
        dtype = df[col].dtype
        n_unique = df[col].nunique()
        print(f"     {i}. {col} ({dtype}, {n_unique} unique values)")
    
    print(f"\n   First 3 rows:")
    print(df.head(3).to_string(index=False))
    
    print(f"\n   Sample values:")
    for col in df.columns[:5]:  # Show first 5 columns
        sample = df[col].dropna().unique()[:3].tolist()
        print(f"     {col}: {sample}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Intelligent Dataset Preparation for Task 3')
    parser.add_argument('--input', default='Datasets_Raw', 
                       help='Input directory with dataset folders (default: Datasets_Raw)')
    parser.add_argument('--output', default='Datasets',
                       help='Output directory for CSV files (default: Datasets)')
    parser.add_argument('--dataset', type=str,
                       help='Prepare only specific dataset')
    parser.add_argument('--info', type=str,
                       help='Show info about a CSV file')
    
    args = parser.parse_args()
    
    if args.info:
        quick_dataset_info(args.info)
    
    elif args.dataset:
        prep = DatasetPreparation()
        input_path = Path(args.input)
        output_path = Path(args.output)
        prep.prepare_dataset(args.dataset, input_path, output_path)
    
    else:
        prep = DatasetPreparation()
        successful, failed = prep.prepare_all_datasets(args.input, args.output)
        
        print("\n" + "="*80)
        print("NEXT STEPS")
        print("="*80)
        print("\n1. Verify the prepared datasets:")
        print("   python prepare_datasets.py --info Datasets/iris.csv")
        print("\n2. Start Task 3 workflow:")
        print("   python task3_complete_workflow.py --step 1")