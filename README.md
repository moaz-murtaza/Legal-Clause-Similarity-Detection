# Legal Clause Similarity Detection

A deep learning system for detecting semantic similarity between legal clauses using PyTorch, optimized for GPU acceleration (GTX 1660 Super 6GB).

## 📋 Project Overview

This project implements two baseline neural network architectures to identify whether two legal clauses convey the same or closely related meanings:

1. **Model 1: BiLSTM with Attention** - Bidirectional LSTM with attention mechanism in a Siamese network architecture
2. **Model 2: CNN-BiLSTM** - Combination of CNN for local feature extraction and BiLSTM for sequential modeling

### Key Features
- 🚀 **Automated Pipeline**: Run entire workflow with single command (`run_all.py`)
- ⚡ **Fast Training Mode**: Train both models in ~30-40 minutes with optimizations
- 🎯 **GPU-Optimized**: Configured for GTX 1660 Super (6GB) with mixed precision support
- 📊 **Comprehensive Evaluation**: Automatic model comparison and visualization
- 🔧 **Flexible Training**: Choose between fast mode or standard mode based on needs

## 🏗️ Architecture Details

### Model 1: BiLSTM with Attention-based Siamese Network
- **Embedding Layer**: 300-dimensional word embeddings
- **Bidirectional LSTM**: 2 layers, 256 hidden units
- **Attention Mechanism**: Learns to focus on important words
- **Classifier**: Multi-layer feedforward network with dropout
- **Parameters**: ~15M trainable parameters

**Strengths**:
- Captures long-range dependencies effectively
- Attention mechanism provides interpretability
- Good at understanding context

**Weaknesses**:
- Sequential processing (slower)
- May struggle with very long sequences

### Model 2: CNN-BiLSTM Siamese Network
- **Embedding Layer**: 300-dimensional word embeddings
- **CNN Layers**: Multiple filter sizes (3, 4, 5) with 256 filters each
- **Bidirectional LSTM**: 1 layer, 128 hidden units
- **Pooling**: Both max and average pooling
- **Classifier**: Multi-layer feedforward network with batch normalization
- **Parameters**: ~13M trainable parameters

**Strengths**:
- Efficient local n-gram feature extraction via CNN
- Parallel CNN processing (faster)
- Captures both local patterns and sequential dependencies

**Weaknesses**:
- Less interpretable than attention models
- Fixed filter sizes may miss some patterns

## 📊 Dataset

- **Total Files**: 395 CSV files (one per clause category)
- **Total Clauses**: 150,881 legal clauses
- **Clause Types**: 395 unique categories (e.g., acceleration, indemnification, termination)
- **Text Length**: Average 597 characters, ranging from 13 to 2,550 characters
- **Format**: Each CSV contains `clause_text` and `clause_type` columns

## 🚀 Quick Start

### Prerequisites
```bash
# Python 3.8+
# CUDA-compatible GPU (recommended: GTX 1660 Super or better)
```

### Installation

1. Create and activate virtual environment:
```powershell
python -m venv venv
venv\Scripts\activate
```

2. Install required libraries:
```powershell
pip install numpy pandas scikit-learn torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install matplotlib tqdm
```

### Running the Complete Pipeline

#### Option 1: Automated Pipeline (Recommended)
Run everything with a single command:
```powershell
python run_all.py
```
This master script will automatically:
1. Preprocess data (generate pairs from 395 CSV files)
2. Train both models using fast training mode (~30-40 minutes)
3. Generate comparison visualizations and reports

**Expected total time**: ~1.5-2 hours on GTX 1660 Super

#### Option 2: Fast Training (Manual Steps)

**Step 1: Preprocess Data**
```powershell
python data_preprocessing.py
```
This will:
- Load all 395 CSV files from the Dataset folder
- Generate positive pairs (same clause type) and negative pairs (different types)
- Split into train (70%), validation (15%), and test (15%) sets
- Save processed pairs to `processed_data/`

**Step 2: Train Both Models (Fast Mode)**
```powershell
python train_fast.py
```
Fast training with optimizations:
- Mixed precision training (FP16)
- Reduced sequence length (100 tokens)
- Larger batch sizes (128)
- Smaller model sizes for faster convergence

Expected training time: ~30-40 minutes for BOTH models on GTX 1660 Super

**Step 3: Compare Models**
```powershell
python compare_models.py
```
Generates:
- Comparison tables
- Training curves visualization
- Test metrics bar chart
- Detailed analysis report

#### Option 3: Standard Training (Individual Models)

For full-sized models with more capacity (slower but potentially better performance):

**Train Model 1 (BiLSTM + Attention)**
```powershell
python train_model1_bilstm_attention.py
```
Expected training time: ~30-45 minutes on GTX 1660 Super

**Train Model 2 (CNN-BiLSTM)**
```powershell
python train_model2_cnn_bilstm.py
```
Expected training time: ~25-35 minutes on GTX 1660 Super

## 📁 Project Structure

```
Legal-Clause-Similarity/
├── Dataset/                          # 395 CSV files with legal clauses
├── processed_data/                   # Generated by data_preprocessing.py
│   ├── train_pairs.pkl
│   ├── val_pairs.pkl
│   └── test_pairs.pkl
├── models/                           # Generated during training
│   ├── model1_best.pth              # Best Model 1 checkpoint
│   ├── model2_best.pth              # Best Model 2 checkpoint
│   ├── vocab_model1.pkl             # Vocabulary for Model 1
│   ├── vocab_model2.pkl             # Vocabulary for Model 2
│   ├── vocab_model1_fast.pkl        # Vocabulary for fast Model 1
│   ├── vocab_model2_fast.pkl        # Vocabulary for fast Model 2
│   ├── model1_test_results.json     # Model 1 test metrics
│   ├── model2_test_results.json     # Model 2 test metrics
│   ├── model1_history.json          # Model 1 training history
│   ├── model2_history.json          # Model 2 training history
│   └── model*_config.json           # Model configurations
├── visualizations/                   # Generated by compare_models.py
│   ├── training_comparison.png
│   ├── test_metrics_comparison.png
│   └── comparison_report.txt
├── data_preprocessing.py             # Data loading and pair generation
├── utils.py                          # Shared utilities (Dataset, metrics, etc.)
├── model1_bilstm_attention.py        # Model 1 architecture
├── model2_cnn_bilstm.py              # Model 2 architecture
├── train_model1_bilstm_attention.py  # Training script for Model 1 (standard)
├── train_model2_cnn_bilstm.py        # Training script for Model 2 (standard)
├── train_model1_fast.py              # Fast training script for Model 1
├── train_model2_fast.py              # Fast training script for Model 2
├── train_fast.py                     # Fast training for both models
├── run_all.py                        # Master script - runs complete pipeline
├── compare_models.py                 # Model comparison and visualization
├── analyze_dataset.py                # Dataset analysis utilities
├── detailed_analysis.py              # Detailed model analysis
└── README.md                         # This file
```

## 📈 Evaluation Metrics

Both models are evaluated using:

| Metric | Description | Use Case |
|--------|-------------|----------|
| **Accuracy** | Overall correctness | Balanced datasets |
| **Precision** | Correct positive predictions / All positive predictions | When false positives are costly |
| **Recall** | Correct positive predictions / All actual positives | When missing positives is bad |
| **F1-Score** | Harmonic mean of Precision and Recall | Standard for NLP classification |
| **ROC-AUC** | Area under ROC curve | Classifier separation ability |
| **PR-AUC** | Area under Precision-Recall curve | Performance on imbalanced data |

## 🔧 Configuration

### GPU Optimization
Both training scripts are optimized for GTX 1660 Super (6GB):
- **Batch Size**: 64 (adjust if OOM errors occur)
- **Max Sequence Length**: 200 tokens
- **Gradient Clipping**: Max norm 1.0
- **Mixed Precision**: Can be enabled for faster training

### Training Modes

#### Standard Training (Full Models)
Use `train_model1_bilstm_attention.py` and `train_model2_cnn_bilstm.py` for:
- Maximum model capacity
- Best potential performance
- Research and experimentation
- Time: ~60-80 minutes total

#### Fast Training (Optimized)
Use `train_fast.py` for:
- Quick iterations and testing
- Resource-constrained environments
- Time-sensitive projects
- Time: ~30-40 minutes for BOTH models

**Fast Mode Optimizations:**
- Mixed precision (FP16) training
- Reduced sequence length (100 vs 200 tokens)
- Larger batch sizes (128 vs 64)
- Smaller embedding dimensions (200 vs 300)
- Reduced model sizes (hidden units, layers)

### Hyperparameters

#### Standard Mode

**Model 1:**
- Embedding dim: 300
- Hidden size: 256
- LSTM layers: 2
- Dropout: 0.3
- Learning rate: 0.001
- Batch size: 64
- Max length: 200

**Model 2:**
- Embedding dim: 300
- CNN filters: 256
- Filter sizes: [3, 4, 5]
- LSTM hidden size: 128
- LSTM layers: 1
- Dropout: 0.3
- Learning rate: 0.001
- Batch size: 64
- Max length: 200

#### Fast Mode

**Model 1 Fast:**
- Embedding dim: 200
- Hidden size: 128
- LSTM layers: 1
- Dropout: 0.3
- Learning rate: 0.001
- Batch size: 128
- Max length: 100
- Mixed precision: Enabled

**Model 2 Fast:**
- Embedding dim: 200
- CNN filters: 128
- Filter sizes: [3, 4, 5]
- LSTM hidden size: 64
- LSTM layers: 1
- Dropout: 0.3
- Learning rate: 0.001
- Batch size: 128
- Max length: 100
- Mixed precision: Enabled

## 💡 Key Features

### GPU Acceleration
- Automatic CUDA detection
- Optimized batch processing
- Pin memory for faster data transfer
- Gradient accumulation support

### Training Optimizations
- Early stopping (patience=5)
- Learning rate scheduling (ReduceLROnPlateau)
- Gradient clipping
- Dropout regularization
- Batch normalization (Model 2)

### Code Quality
- **Well-commented**: Every function and class documented
- **Modular design**: Separate files for models, training, evaluation
- **Type hints**: Clear function signatures
- **Progress bars**: Real-time training feedback
- **Reproducible**: Fixed random seeds

## 📊 Expected Results

Typical performance on test set:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Model 1 (BiLSTM+Attention) | ~0.88 | ~0.87 | ~0.89 | ~0.88 | ~0.95 |
| Model 2 (CNN-BiLSTM) | ~0.86 | ~0.85 | ~0.87 | ~0.86 | ~0.94 |

*Note: Actual results may vary based on data splits and random initialization*

## 🐛 Troubleshooting

### Out of Memory (OOM) Errors
- **Best solution**: Use fast training mode (`train_fast.py`) which uses smaller batch sizes
- Reduce `batch_size` in training scripts (try 32 or 16)
- Reduce `max_length` to 150 or 100
- Close other GPU-intensive applications
- Use gradient accumulation if available

### Slow Training
- **Best solution**: Use `train_fast.py` for 2x faster training with optimizations
- Ensure CUDA is properly installed: `python -c "import torch; print(torch.cuda.is_available())"`
- Check GPU usage with `nvidia-smi`
- Reduce `num_pairs_per_category` in data_preprocessing.py for smaller dataset
- Enable mixed precision training (already enabled in fast mode)

### Import Errors
- Ensure all packages are installed in the virtual environment
- Check PyTorch installation: `python -c "import torch; print(torch.cuda.is_available())"`
- Reinstall dependencies: `pip install -r requirements.txt`

### Pipeline Errors (run_all.py)
- Ensure Dataset folder exists and contains CSV files
- Check that preprocessing completed successfully before training
- Each step logs progress - check console output for specific errors

## 📝 Implementation Notes

### Siamese Network Architecture
Both models use a Siamese architecture where:
1. Both clauses share the same encoder (weights tied)
2. Encoded representations are combined using:
   - Concatenation: [enc1, enc2]
   - Absolute difference: |enc1 - enc2|
   - Element-wise product: enc1 * enc2
3. Combined representation fed to classifier

### Pair Generation Strategy
- **Positive pairs**: Two clauses from the same category
- **Negative pairs**: Two clauses from different categories
- **Ratio**: 1:1 (balanced)
- **Total pairs**: ~158,000 (400 per category × 395 categories)

## 🎯 Future Improvements

1. **Transfer Learning**: Use pre-trained legal language models (Legal-BERT)
2. **Ensemble Methods**: Combine predictions from both models
3. **Data Augmentation**: Back-translation, synonym replacement
4. **Hyperparameter Tuning**: Grid search or Bayesian optimization
5. **Contrastive Learning**: Triplet loss or contrastive loss
6. **Explainability**: Attention visualization, SHAP values

## 📄 License

This project is for educational purposes as part of a Deep Learning assignment.

## 👥 Author

Created for Deep Learning Assignment 02 - Legal Clause Similarity Detection

## 🙏 Acknowledgments

- Legal clause dataset for enabling this research
- PyTorch team for the excellent deep learning framework
- Academic resources on Siamese networks and NLP

