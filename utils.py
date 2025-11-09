"""
Shared Utilities for Legal Clause Similarity Models
===================================================
Contains: Dataset class, vocabulary builder, metrics, and helper functions
"""

import torch
from torch.utils.data import Dataset
import pickle
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, average_precision_score
from collections import Counter
import re


class Vocabulary:
    """
    Builds and manages vocabulary for text tokenization.
    """
    
    def __init__(self, max_vocab_size=50000, min_freq=2):
        """
        Initialize vocabulary.
        
        Args:
            max_vocab_size: Maximum vocabulary size
            min_freq: Minimum frequency for a word to be included
        """
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.word_freq = Counter()
        
    def build_vocab(self, texts):
        """
        Build vocabulary from a list of texts.
        
        Args:
            texts: List of text strings
        """
        print("Building vocabulary...")
        
        # Count word frequencies
        for text in texts:
            tokens = self.tokenize(text)
            self.word_freq.update(tokens)
        
        # Select most frequent words
        most_common = self.word_freq.most_common(self.max_vocab_size - 2)
        
        # Add to vocabulary if frequency >= min_freq
        idx = 2
        for word, freq in most_common:
            if freq >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        print(f"Vocabulary size: {len(self.word2idx)}")
        print(f"Most common words: {most_common[:10]}")
        
    def tokenize(self, text):
        """
        Tokenize text into words.
        
        Args:
            text: Input text string
            
        Returns:
            List of tokens
        """
        # Convert to lowercase and split by non-alphanumeric characters
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens
    
    def encode(self, text, max_length=None):
        """
        Encode text to list of indices.
        
        Args:
            text: Input text string
            max_length: Maximum sequence length (truncate if longer)
            
        Returns:
            List of token indices
        """
        tokens = self.tokenize(text)
        
        # Convert to indices
        indices = [self.word2idx.get(token, self.word2idx['<UNK>']) for token in tokens]
        
        # Truncate if necessary
        if max_length and len(indices) > max_length:
            indices = indices[:max_length]
        
        return indices
    
    def save(self, filepath):
        """Save vocabulary to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(filepath):
        """Load vocabulary from file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


class ClausePairDataset(Dataset):
    """
    PyTorch Dataset for clause pairs.
    """
    
    def __init__(self, pairs, vocab, max_length=200):
        """
        Initialize dataset.
        
        Args:
            pairs: List of (clause1, clause2, label) tuples
            vocab: Vocabulary object
            max_length: Maximum sequence length
        """
        self.pairs = pairs
        self.vocab = vocab
        self.max_length = max_length
        
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        """
        Get a single item from the dataset.
        
        Returns:
            dict with keys: clause1, clause2, label, len1, len2
        """
        clause1, clause2, label = self.pairs[idx]
        
        # Encode clauses
        encoded1 = self.vocab.encode(clause1, self.max_length)
        encoded2 = self.vocab.encode(clause2, self.max_length)
        
        # Get actual lengths (before padding)
        len1 = len(encoded1)
        len2 = len(encoded2)
        
        # Pad sequences
        encoded1 = self.pad_sequence(encoded1, self.max_length)
        encoded2 = self.pad_sequence(encoded2, self.max_length)
        
        return {
            'clause1': torch.LongTensor(encoded1),
            'clause2': torch.LongTensor(encoded2),
            'label': torch.FloatTensor([label]),
            'len1': torch.LongTensor([len1]),
            'len2': torch.LongTensor([len2])
        }
    
    @staticmethod
    def pad_sequence(sequence, max_length):
        """
        Pad sequence to max_length.
        
        Args:
            sequence: List of indices
            max_length: Target length
            
        Returns:
            Padded sequence
        """
        if len(sequence) < max_length:
            sequence = sequence + [0] * (max_length - len(sequence))
        return sequence


def calculate_metrics(y_true, y_pred, y_scores):
    """
    Calculate all evaluation metrics.
    
    Args:
        y_true: True labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        y_scores: Prediction probabilities (for AUC)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    
    # Calculate AUC metrics if we have both classes
    if len(np.unique(y_true)) > 1:
        metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
        metrics['pr_auc'] = average_precision_score(y_true, y_scores)
    else:
        metrics['roc_auc'] = 0.0
        metrics['pr_auc'] = 0.0
    
    return metrics


def print_metrics(metrics, prefix=""):
    """
    Pretty print metrics.
    
    Args:
        metrics: Dictionary of metric values
        prefix: Prefix string (e.g., "Train", "Val", "Test")
    """
    print(f"\n{prefix} Metrics:")
    print("-" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:    {metrics['pr_auc']:.4f}")


class EarlyStopping:
    """
    Early stopping to stop training when validation loss doesn't improve.
    """
    
    def __init__(self, patience=5, min_delta=0.0, mode='min'):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for loss, 'max' for accuracy/f1
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        """
        Check if training should stop.
        
        Args:
            score: Current validation metric
            
        Returns:
            True if should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        # Check for improvement
        if self.mode == 'min':
            improved = (self.best_score - score) > self.min_delta
        else:  # mode == 'max'
            improved = (score - self.best_score) > self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False


def load_pairs(filepath):
    """
    Load clause pairs from pickle file.
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        List of (clause1, clause2, label) tuples
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_model_checkpoint(model, optimizer, epoch, metrics, filepath):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        metrics: Dictionary of metrics
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_model_checkpoint(model, optimizer, filepath, device):
    """
    Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        filepath: Path to checkpoint file
        device: Device to load model to
        
    Returns:
        epoch, metrics
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['metrics']


def count_parameters(model):
    """
    Count trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

