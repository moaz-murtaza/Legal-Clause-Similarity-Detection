"""
FAST Training Script for Model 1: BiLSTM with Attention
========================================================
Optimized for speed - target: 1 epoch in ~2 minutes on GTX 1660 Super
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast as cuda_autocast, GradScaler as CudaGradScaler
from tqdm import tqdm
import numpy as np
import os
import json

from model1_bilstm_attention import BiLSTMAttentionSiamese
from utils import (
    Vocabulary, ClausePairDataset, load_pairs,
    calculate_metrics, print_metrics, EarlyStopping,
    save_model_checkpoint, count_parameters
)


def train_epoch(model, dataloader, criterion, optimizer, scaler, device):
    """Train for one epoch with mixed precision."""
    model.train()
    total_loss = 0
    all_labels = []
    all_preds = []
    all_scores = []
    
    pbar = tqdm(dataloader, desc="Training")
    
    for batch in pbar:
        clause1 = batch['clause1'].to(device, non_blocking=True)
        clause2 = batch['clause2'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        len1 = batch['len1'].squeeze().to(device, non_blocking=True)
        len2 = batch['len2'].squeeze().to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
        
        # Mixed precision forward pass
        with cuda_autocast():
            outputs = model(clause1, clause2, len1, len2)
            loss = criterion(outputs, labels)
        
        # Mixed precision backward pass
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        all_labels.extend(labels.cpu().numpy())
        # Apply sigmoid to logits for scores
        scores = torch.sigmoid(outputs).detach().cpu().numpy()
        all_scores.extend(scores)
        all_preds.extend((outputs > 0).float().detach().cpu().numpy())  # Threshold at 0 for logits
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    all_labels = np.array(all_labels).flatten()
    all_preds = np.array(all_preds).flatten()
    all_scores = np.array(all_scores).flatten()
    metrics = calculate_metrics(all_labels, all_preds, all_scores)
    
    return avg_loss, metrics


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    all_labels = []
    all_preds = []
    all_scores = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            clause1 = batch['clause1'].to(device, non_blocking=True)
            clause2 = batch['clause2'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            len1 = batch['len1'].squeeze().to(device, non_blocking=True)
            len2 = batch['len2'].squeeze().to(device, non_blocking=True)
            
            with cuda_autocast():
                outputs = model(clause1, clause2, len1, len2)
                loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            all_labels.extend(labels.cpu().numpy())
            # Apply sigmoid to logits for scores
            scores = torch.sigmoid(outputs).cpu().numpy()
            all_scores.extend(scores)
            all_preds.extend((outputs > 0).float().cpu().numpy())  # Threshold at 0 for logits
    
    avg_loss = total_loss / len(dataloader)
    all_labels = np.array(all_labels).flatten()
    all_preds = np.array(all_preds).flatten()
    all_scores = np.array(all_scores).flatten()
    metrics = calculate_metrics(all_labels, all_preds, all_scores)
    
    return avg_loss, metrics


def main():
    """Main training function - OPTIMIZED FOR SPEED."""
    print("=" * 80)
    print("FAST TRAINING - MODEL 1: BiLSTM with Attention")
    print("=" * 80)
    
    # SPEED-OPTIMIZED Configuration
    config = {
        'batch_size': 128,      # Increased for better GPU utilization
        'max_length': 100,      # Reduced from 200 (major speedup!)
        'num_epochs': 15,       # Reduced epochs
        'learning_rate': 0.002, # Slightly higher LR
        'weight_decay': 1e-5,
        'patience': 3,          # Reduced patience
        'vocab_max_size': 30000, # Reduced vocab
        'vocab_min_freq': 3,
        # Model size reduced
        'embedding_dim': 200,   # Reduced from 300
        'hidden_size': 128,     # Reduced from 256
        'num_layers': 1,        # Reduced from 2
        'dropout': 0.2,
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        # Enable TF32 for faster training on Ampere+ GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True  # Auto-tune for faster training
    
    # Load data
    print("\n" + "-" * 80)
    print("Loading Data")
    print("-" * 80)
    
    train_pairs = load_pairs('processed_data/train_pairs.pkl')
    val_pairs = load_pairs('processed_data/val_pairs.pkl')
    test_pairs = load_pairs('processed_data/test_pairs.pkl')
    
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Val pairs: {len(val_pairs)}")
    print(f"Test pairs: {len(test_pairs)}")
    
    # Build vocabulary
    print("\n" + "-" * 80)
    print("Building Vocabulary")
    print("-" * 80)
    
    vocab = Vocabulary(max_vocab_size=config['vocab_max_size'], 
                      min_freq=config['vocab_min_freq'])
    train_texts = [pair[0] for pair in train_pairs] + [pair[1] for pair in train_pairs]
    vocab.build_vocab(train_texts)
    
    os.makedirs('models', exist_ok=True)
    vocab.save('models/vocab_model1_fast.pkl')
    
    # Create datasets
    print("\n" + "-" * 80)
    print("Creating Datasets")
    print("-" * 80)
    
    train_dataset = ClausePairDataset(train_pairs, vocab, config['max_length'])
    val_dataset = ClausePairDataset(val_pairs, vocab, config['max_length'])
    test_dataset = ClausePairDataset(test_pairs, vocab, config['max_length'])
    
    # Optimized dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'] * 2,  # Larger batch for validation
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'] * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Create SMALLER, FASTER model
    print("\n" + "-" * 80)
    print("Creating Model")
    print("-" * 80)
    
    model = BiLSTMAttentionSiamese(
        vocab_size=len(vocab.word2idx),
        embedding_dim=config['embedding_dim'],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout']
    ).to(device)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Loss and optimizer (BCEWithLogitsLoss is autocast-safe and more stable)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(  # AdamW is slightly faster
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Mixed precision scaler (FP16 for faster training)
    scaler = CudaGradScaler()
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    # Early stopping
    early_stopping = EarlyStopping(patience=config['patience'], mode='min')
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_metrics': [],
        'val_metrics': []
    }
    
    best_val_f1 = 0.0
    
    # Training loop
    print("\n" + "=" * 80)
    print("Training (FAST MODE)")
    print("=" * 80)
    
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs']}")
        print("-" * 80)
        
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        
        # Validate
        val_loss, val_metrics = evaluate(
            model, val_loader, criterion, device
        )
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_metrics'].append(train_metrics)
        history['val_metrics'].append(val_metrics)
        
        print(f"\nTrain Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Train F1: {train_metrics['f1']:.4f} | Val F1: {val_metrics['f1']:.4f}")
        print(f"Val Acc: {val_metrics['accuracy']:.4f} | Val AUC: {val_metrics['roc_auc']:.4f}")
        
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            save_model_checkpoint(
                model, optimizer, epoch, val_metrics,
                'models/model1_best.pth'
            )
            print(f"✓ Best model saved (F1: {best_val_f1:.4f})")
        
        if early_stopping(val_loss):
            print(f"\nEarly stopping triggered after epoch {epoch + 1}")
            break
    
    # Test
    print("\n" + "=" * 80)
    print("Testing Best Model")
    print("=" * 80)
    
    checkpoint = torch.load('models/model1_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_metrics = evaluate(model, test_loader, criterion, device)
    
    print(f"\nTest Loss: {test_loss:.4f}")
    print_metrics(test_metrics, "Test")
    
    # Save results
    test_metrics['test_loss'] = test_loss
    with open('models/model1_test_results.json', 'w') as f:
        json.dump(test_metrics, f, indent=4)
    
    with open('models/model1_history.json', 'w') as f:
        history_serializable = {
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            'train_metrics': [{k: float(v) for k, v in m.items()} 
                             for m in history['train_metrics']],
            'val_metrics': [{k: float(v) for k, v in m.items()} 
                           for m in history['val_metrics']]
        }
        json.dump(history_serializable, f, indent=4)
    
    with open('models/model1_config.json', 'w') as f:
        json.dump(config, f, indent=4)
    
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

