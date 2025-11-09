"""
Model Comparison and Visualization
==================================
Compare the performance of both models and generate visualizations.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import os

try:
    from tabulate import tabulate
except ImportError:
    # Install tabulate if not present
    import subprocess
    subprocess.check_call(["pip", "install", "tabulate"])
    from tabulate import tabulate


def load_results():
    """
    Load results from both models.
    
    Returns:
        Dictionary containing results for both models
    """
    results = {}
    
    # Load Model 1 results
    try:
        with open('models/model1_test_results.json', 'r') as f:
            results['model1_test'] = json.load(f)
        with open('models/model1_history.json', 'r') as f:
            results['model1_history'] = json.load(f)
        with open('models/model1_config.json', 'r') as f:
            results['model1_config'] = json.load(f)
        print("✓ Model 1 results loaded")
    except Exception as e:
        print(f"✗ Error loading Model 1 results: {e}")
        results['model1_test'] = None
    
    # Load Model 2 results
    try:
        with open('models/model2_test_results.json', 'r') as f:
            results['model2_test'] = json.load(f)
        with open('models/model2_history.json', 'r') as f:
            results['model2_history'] = json.load(f)
        with open('models/model2_config.json', 'r') as f:
            results['model2_config'] = json.load(f)
        print("✓ Model 2 results loaded")
    except Exception as e:
        print(f"✗ Error loading Model 2 results: {e}")
        results['model2_test'] = None
    
    return results


def print_comparison_table(results):
    """
    Print a comparison table of test metrics.
    
    Args:
        results: Dictionary containing results for both models
    """
    print("\n" + "=" * 80)
    print("TEST SET PERFORMANCE COMPARISON")
    print("=" * 80 + "\n")
    
    # Prepare data for table
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    table_data = []
    
    for metric in metrics:
        row = [metric.upper().replace('_', '-')]
        
        if results['model1_test']:
            row.append(f"{results['model1_test'][metric]:.4f}")
        else:
            row.append("N/A")
        
        if results['model2_test']:
            row.append(f"{results['model2_test'][metric]:.4f}")
        else:
            row.append("N/A")
        
        # Highlight better score
        if results['model1_test'] and results['model2_test']:
            val1 = results['model1_test'][metric]
            val2 = results['model2_test'][metric]
            if val1 > val2:
                row.append("Model 1 ✓")
            elif val2 > val1:
                row.append("Model 2 ✓")
            else:
                row.append("Tie")
        else:
            row.append("N/A")
        
        table_data.append(row)
    
    headers = ['Metric', 'Model 1\n(BiLSTM+Attention)', 'Model 2\n(CNN-BiLSTM)', 'Winner']
    print(tabulate(table_data, headers=headers, tablefmt='grid'))
    
    # Summary
    print("\n" + "-" * 80)
    print("SUMMARY")
    print("-" * 80)
    
    if results['model1_test'] and results['model2_test']:
        wins_model1 = sum(1 for row in table_data if "Model 1" in row[-1])
        wins_model2 = sum(1 for row in table_data if "Model 2" in row[-1])
        
        print(f"\nModel 1 (BiLSTM + Attention) wins: {wins_model1} metrics")
        print(f"Model 2 (CNN-BiLSTM) wins: {wins_model2} metrics")
        
        if wins_model1 > wins_model2:
            print("\n🏆 Overall Winner: Model 1 (BiLSTM + Attention)")
        elif wins_model2 > wins_model1:
            print("\n🏆 Overall Winner: Model 2 (CNN-BiLSTM)")
        else:
            print("\n🤝 Both models perform equally well")


def plot_training_curves(results):
    """
    Plot training and validation curves for both models.
    
    Args:
        results: Dictionary containing results for both models
    """
    os.makedirs('visualizations', exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training Performance Comparison', fontsize=16, fontweight='bold')
    
    metrics_to_plot = [
        ('Loss', 'train_loss', 'val_loss'),
        ('Accuracy', 'accuracy'),
        ('F1-Score', 'f1'),
        ('Precision', 'precision'),
        ('Recall', 'recall'),
        ('ROC-AUC', 'roc_auc')
    ]
    
    for idx, metric_info in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        
        if metric_info[0] == 'Loss':
            # Special handling for loss
            title, train_key, val_key = metric_info
            
            if results['model1_history']:
                epochs1 = range(1, len(results['model1_history'][train_key]) + 1)
                ax.plot(epochs1, results['model1_history'][train_key], 
                       'b-', label='Model 1 Train', linewidth=2)
                ax.plot(epochs1, results['model1_history'][val_key], 
                       'b--', label='Model 1 Val', linewidth=2)
            
            if results['model2_history']:
                epochs2 = range(1, len(results['model2_history'][train_key]) + 1)
                ax.plot(epochs2, results['model2_history'][train_key], 
                       'r-', label='Model 2 Train', linewidth=2)
                ax.plot(epochs2, results['model2_history'][val_key], 
                       'r--', label='Model 2 Val', linewidth=2)
        else:
            # Handling for other metrics
            title, metric_key = metric_info
            
            if results['model1_history']:
                train_vals1 = [m[metric_key] for m in results['model1_history']['train_metrics']]
                val_vals1 = [m[metric_key] for m in results['model1_history']['val_metrics']]
                epochs1 = range(1, len(train_vals1) + 1)
                ax.plot(epochs1, train_vals1, 'b-', label='Model 1 Train', linewidth=2)
                ax.plot(epochs1, val_vals1, 'b--', label='Model 1 Val', linewidth=2)
            
            if results['model2_history']:
                train_vals2 = [m[metric_key] for m in results['model2_history']['train_metrics']]
                val_vals2 = [m[metric_key] for m in results['model2_history']['val_metrics']]
                epochs2 = range(1, len(train_vals2) + 1)
                ax.plot(epochs2, train_vals2, 'r-', label='Model 2 Train', linewidth=2)
                ax.plot(epochs2, val_vals2, 'r--', label='Model 2 Val', linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel(title, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('visualizations/training_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Training curves saved to visualizations/training_comparison.png")
    plt.close()


def plot_test_metrics_comparison(results):
    """
    Plot bar chart comparing test metrics.
    
    Args:
        results: Dictionary containing results for both models
    """
    if not results['model1_test'] or not results['model2_test']:
        print("✗ Cannot plot test metrics comparison (missing results)")
        return
    
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'PR-AUC']
    
    model1_scores = [results['model1_test'][m] for m in metrics]
    model2_scores = [results['model2_test'][m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, model1_scores, width, label='Model 1 (BiLSTM+Attention)', 
                   color='#3498db', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, model2_scores, width, label='Model 2 (CNN-BiLSTM)', 
                   color='#e74c3c', edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Test Set Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig('visualizations/test_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Test metrics comparison saved to visualizations/test_metrics_comparison.png")
    plt.close()


def generate_detailed_report(results):
    """
    Generate a detailed text report.
    
    Args:
        results: Dictionary containing results for both models
    """
    report_path = 'visualizations/comparison_report.txt'
    
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("LEGAL CLAUSE SIMILARITY - MODEL COMPARISON REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        # Model 1
        f.write("MODEL 1: BiLSTM with Attention-based Siamese Network\n")
        f.write("-" * 80 + "\n")
        if results['model1_test']:
            f.write("\nTest Set Performance:\n")
            for key, value in results['model1_test'].items():
                if key != 'test_loss':
                    f.write(f"  {key.upper():12s}: {value:.4f}\n")
            
            if results['model1_history']:
                num_epochs = len(results['model1_history']['train_loss'])
                f.write(f"\nTraining Details:\n")
                f.write(f"  Total Epochs: {num_epochs}\n")
                f.write(f"  Final Train Loss: {results['model1_history']['train_loss'][-1]:.4f}\n")
                f.write(f"  Final Val Loss: {results['model1_history']['val_loss'][-1]:.4f}\n")
        else:
            f.write("  Results not available\n")
        
        f.write("\n")
        
        # Model 2
        f.write("MODEL 2: CNN-BiLSTM Siamese Network\n")
        f.write("-" * 80 + "\n")
        if results['model2_test']:
            f.write("\nTest Set Performance:\n")
            for key, value in results['model2_test'].items():
                if key != 'test_loss':
                    f.write(f"  {key.upper():12s}: {value:.4f}\n")
            
            if results['model2_history']:
                num_epochs = len(results['model2_history']['train_loss'])
                f.write(f"\nTraining Details:\n")
                f.write(f"  Total Epochs: {num_epochs}\n")
                f.write(f"  Final Train Loss: {results['model2_history']['train_loss'][-1]:.4f}\n")
                f.write(f"  Final Val Loss: {results['model2_history']['val_loss'][-1]:.4f}\n")
        else:
            f.write("  Results not available\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        
        if results['model1_test'] and results['model2_test']:
            f.write("Strengths and Weaknesses:\n\n")
            
            f.write("Model 1 (BiLSTM + Attention):\n")
            f.write("  Strengths:\n")
            f.write("    - Attention mechanism helps identify important words/phrases\n")
            f.write("    - Good at capturing long-range dependencies\n")
            f.write("    - Interpretable through attention weights\n")
            f.write("  Weaknesses:\n")
            f.write("    - Sequential processing can be slower\n")
            f.write("    - May struggle with very long sequences\n\n")
            
            f.write("Model 2 (CNN-BiLSTM):\n")
            f.write("  Strengths:\n")
            f.write("    - CNN extracts local n-gram patterns efficiently\n")
            f.write("    - Combination of CNN and LSTM captures both local and global features\n")
            f.write("    - Parallel CNN processing is faster\n")
            f.write("  Weaknesses:\n")
            f.write("    - May miss some long-range dependencies\n")
            f.write("    - Less interpretable than attention-based models\n\n")
            
            # Determine winner
            f1_1 = results['model1_test']['f1']
            f1_2 = results['model2_test']['f1']
            
            f.write("Recommendation:\n")
            if f1_1 > f1_2:
                diff = (f1_1 - f1_2) * 100
                f.write(f"  Model 1 performs better (F1 difference: +{diff:.2f}%)\n")
                f.write("  Recommended for production use when interpretability is important.\n")
            elif f1_2 > f1_1:
                diff = (f1_2 - f1_1) * 100
                f.write(f"  Model 2 performs better (F1 difference: +{diff:.2f}%)\n")
                f.write("  Recommended for production use when speed is important.\n")
            else:
                f.write("  Both models perform similarly.\n")
                f.write("  Choose based on interpretability needs (Model 1) vs speed (Model 2).\n")
    
    print(f"✓ Detailed report saved to {report_path}")


def main():
    """
    Main comparison function.
    """
    print("\n" + "=" * 80)
    print("LEGAL CLAUSE SIMILARITY - MODEL COMPARISON")
    print("=" * 80)
    
    # Load results
    print("\nLoading results...")
    results = load_results()
    
    # Print comparison table
    print_comparison_table(results)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_training_curves(results)
    plot_test_metrics_comparison(results)
    
    # Generate detailed report
    print("\nGenerating detailed report...")
    generate_detailed_report(results)
    
    print("\n" + "=" * 80)
    print("Comparison Complete!")
    print("=" * 80)
    print("\nGenerated files:")
    print("- visualizations/training_comparison.png")
    print("- visualizations/test_metrics_comparison.png")
    print("- visualizations/comparison_report.txt")


if __name__ == "__main__":
    main()

