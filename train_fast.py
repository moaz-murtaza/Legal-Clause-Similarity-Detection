"""
Quick Training Script - Trains both models FAST
================================================
Target: ~2 minutes per epoch, ~30-40 minutes total
"""

import subprocess
import sys
import time


def run_training(script_name, model_name):
    """Run a training script."""
    print("\n" + "=" * 80)
    print(f"Training {model_name}")
    print("=" * 80)
    
    start_time = time.time()
    
    try:
        subprocess.run(['python', script_name], check=True)
        elapsed = time.time() - start_time
        print(f"\n✓ {model_name} training completed in {elapsed/60:.1f} minutes")
        return True
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n✗ {model_name} training failed after {elapsed/60:.1f} minutes")
        return False


def main():
    print("\n" + "=" * 80)
    print("FAST TRAINING MODE - Both Models")
    print("=" * 80)
    print("\nOptimizations enabled:")
    print("  ✓ Mixed precision training (FP16)")
    print("  ✓ Reduced sequence length (100 tokens)")
    print("  ✓ Smaller model sizes")
    print("  ✓ Larger batch sizes (128)")
    print("  ✓ Optimized data loading")
    print("\nExpected time: ~30-40 minutes total for both models\n")
    
    overall_start = time.time()
    
    # Train Model 1
    success1 = run_training('train_model1_fast.py', 'Model 1 (BiLSTM+Attention)')
    
    # Train Model 2
    success2 = run_training('train_model2_fast.py', 'Model 2 (CNN-BiLSTM)')
    
    overall_elapsed = time.time() - overall_start
    
    # Summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"\nTotal time: {overall_elapsed/60:.1f} minutes")
    
    if success1 and success2:
        print("\n✓ Both models trained successfully!")
        print("\nNext step: Run comparison")
        print("  python compare_models.py")
    elif success1 or success2:
        print("\n⚠️ One model trained successfully")
        if not success1:
            print("  ✗ Model 1 failed")
        if not success2:
            print("  ✗ Model 2 failed")
    else:
        print("\n✗ Both models failed to train")


if __name__ == "__main__":
    main()

