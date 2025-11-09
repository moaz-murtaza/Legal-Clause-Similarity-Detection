"""
Master Script to Run Complete Pipeline
======================================
This script runs the entire pipeline from data preprocessing to model comparison.
"""

import subprocess
import sys
import os
import time


def run_command(command, description):
    """
    Run a command and handle errors.
    
    Args:
        command: Command to run
        description: Description of the step
    """
    print("\n" + "=" * 80)
    print(f"STEP: {description}")
    print("=" * 80)
    print(f"Running: {command}\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=False,
            text=True
        )
        
        elapsed = time.time() - start_time
        print(f"\n✓ {description} completed in {elapsed:.1f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n✗ {description} failed after {elapsed:.1f} seconds")
        print(f"Error: {e}")
        return False


def check_dataset():
    """Check if Dataset folder exists."""
    if not os.path.exists('Dataset'):
        print("✗ Error: Dataset folder not found!")
        print("  Please ensure the Dataset folder with CSV files is in the current directory.")
        return False
    
    csv_files = [f for f in os.listdir('Dataset') if f.endswith('.csv')]
    if len(csv_files) == 0:
        print("✗ Error: No CSV files found in Dataset folder!")
        return False
    
    print(f"✓ Dataset folder found with {len(csv_files)} CSV files")
    return True


def main():
    """
    Run the complete pipeline.
    """
    print("\n" + "=" * 80)
    print("LEGAL CLAUSE SIMILARITY - COMPLETE PIPELINE")
    print("=" * 80)
    
    overall_start = time.time()
    
    # Check dataset
    print("\nChecking dataset...")
    if not check_dataset():
        sys.exit(1)
    
    # Define pipeline steps
    steps = [
        {
            'command': 'python data_preprocessing.py',
            'description': 'Data Preprocessing and Pair Generation',
            'required': True
        },
        {
            'command': 'python train_fast.py',
            'description': 'Fast Training - Both Models (BiLSTM + Attention & CNN-BiLSTM)',
            'required': False
        },
        {
            'command': 'python compare_models.py',
            'description': 'Model Comparison and Visualization',
            'required': False
        }
    ]
    
    # Track results
    results = []
    
    # Run each step
    for step in steps:
        success = run_command(step['command'], step['description'])
        results.append({
            'description': step['description'],
            'success': success
        })
        
        if not success and step['required']:
            print("\n✗ Pipeline failed at required step. Stopping.")
            break
        
        # Small delay between steps
        time.sleep(2)
    
    # Print summary
    overall_elapsed = time.time() - overall_start
    
    print("\n" + "=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)
    
    for result in results:
        status = "✓ PASSED" if result['success'] else "✗ FAILED"
        print(f"{status}: {result['description']}")
    
    print(f"\nTotal time: {overall_elapsed / 60:.1f} minutes")
    
    # Check if all steps succeeded
    all_success = all(r['success'] for r in results)
    
    if all_success:
        print("\n" + "=" * 80)
        print("🎉 ALL STEPS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\nGenerated files:")
        print("  Data:")
        print("    - processed_data/train_pairs.pkl")
        print("    - processed_data/val_pairs.pkl")
        print("    - processed_data/test_pairs.pkl")
        print("  Models:")
        print("    - models/model1_best.pth")
        print("    - models/model2_best.pth")
        print("    - models/vocab_model1.pkl")
        print("    - models/vocab_model2.pkl")
        print("  Results:")
        print("    - models/model1_test_results.json")
        print("    - models/model2_test_results.json")
        print("  Visualizations:")
        print("    - visualizations/training_comparison.png")
        print("    - visualizations/test_metrics_comparison.png")
        print("    - visualizations/comparison_report.txt")
        
        print("\nNext steps:")
        print("  1. Check visualizations/ for comparison charts")
        print("  2. Read visualizations/comparison_report.txt for detailed analysis")
        print("  3. Use the best model for your legal clause similarity task!")
    else:
        print("\n" + "=" * 80)
        print("⚠️ PIPELINE COMPLETED WITH ERRORS")
        print("=" * 80)
        print("Please check the error messages above and fix the issues.")


if __name__ == "__main__":
    main()

