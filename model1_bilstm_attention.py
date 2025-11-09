"""
Model 1: BiLSTM with Attention-based Siamese Network
====================================================
Architecture:
- Embedding layer
- Bidirectional LSTM encoder
- Attention mechanism to focus on important words
- Fully connected layers for similarity classification

This is a Siamese network where both clauses share the same encoder weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    Attention mechanism to compute weighted representation of hidden states.
    """
    
    def __init__(self, hidden_size):
        """
        Args:
            hidden_size: Size of LSTM hidden states
        """
        super(AttentionLayer, self).__init__()
        
        # Attention weights calculation
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # *2 for bidirectional
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
    
    def forward(self, lstm_output, lengths):
        """
        Apply attention mechanism.
        
        Args:
            lstm_output: Output from BiLSTM [batch_size, seq_len, hidden_size*2]
            lengths: Actual lengths of sequences [batch_size]
            
        Returns:
            Attended representation [batch_size, hidden_size*2]
        """
        # Calculate attention scores
        attention_scores = self.attention(lstm_output)  # [batch_size, seq_len, 1]
        attention_scores = attention_scores.squeeze(-1)  # [batch_size, seq_len]
        
        # Create mask for padding
        batch_size, seq_len = attention_scores.size()
        mask = torch.arange(seq_len, device=lstm_output.device).unsqueeze(0) < lengths.unsqueeze(1)
        
        # Apply mask (set padded positions to large negative value)
        # Use -1e4 instead of -1e9 for FP16 compatibility
        attention_scores = attention_scores.masked_fill(~mask, -1e4)
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch_size, seq_len]
        
        # Apply attention weights to LSTM output
        attention_weights = attention_weights.unsqueeze(-1)  # [batch_size, seq_len, 1]
        attended_output = torch.sum(lstm_output * attention_weights, dim=1)  # [batch_size, hidden_size*2]
        
        return attended_output


class BiLSTMAttentionEncoder(nn.Module):
    """
    Encoder using BiLSTM with Attention mechanism.
    """
    
    def __init__(self, vocab_size, embedding_dim=300, hidden_size=256, 
                 num_layers=2, dropout=0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_size: Size of LSTM hidden states
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(BiLSTMAttentionEncoder, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention layer
        self.attention = AttentionLayer(hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_ids, lengths):
        """
        Encode input sequence.
        
        Args:
            input_ids: Token indices [batch_size, seq_len]
            lengths: Actual sequence lengths [batch_size]
            
        Returns:
            Encoded representation [batch_size, hidden_size*2]
        """
        # Embedding
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embedding_dim]
        embedded = self.dropout(embedded)
        
        # Pack padded sequence for efficient LSTM processing
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM
        lstm_output, _ = self.lstm(packed)
        
        # Unpack sequence
        lstm_output, _ = nn.utils.rnn.pad_packed_sequence(lstm_output, batch_first=True)
        # lstm_output: [batch_size, seq_len, hidden_size*2]
        
        # Apply attention
        attended = self.attention(lstm_output, lengths)  # [batch_size, hidden_size*2]
        
        return attended


class BiLSTMAttentionSiamese(nn.Module):
    """
    Siamese Network with BiLSTM-Attention encoder for clause similarity.
    """
    
    def __init__(self, vocab_size, embedding_dim=300, hidden_size=256, 
                 num_layers=2, dropout=0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_size: Size of LSTM hidden states
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(BiLSTMAttentionSiamese, self).__init__()
        
        # Shared encoder for both clauses
        self.encoder = BiLSTMAttentionEncoder(
            vocab_size, embedding_dim, hidden_size, num_layers, dropout
        )
        
        # Classifier on top of concatenated representations
        # Input: [encoded1, encoded2, abs(encoded1-encoded2), encoded1*encoded2]
        classifier_input_size = hidden_size * 2 * 4  # 4 types of features
        
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
            # No Sigmoid - use BCEWithLogitsLoss instead for numerical stability
        )
    
    def forward(self, clause1, clause2, len1, len2):
        """
        Forward pass for clause pair.
        
        Args:
            clause1: First clause token indices [batch_size, seq_len]
            clause2: Second clause token indices [batch_size, seq_len]
            len1: Lengths of first clauses [batch_size]
            len2: Lengths of second clauses [batch_size]
            
        Returns:
            Similarity scores [batch_size, 1]
        """
        # Encode both clauses using shared encoder
        encoded1 = self.encoder(clause1, len1)  # [batch_size, hidden_size*2]
        encoded2 = self.encoder(clause2, len2)  # [batch_size, hidden_size*2]
        
        # Combine representations using multiple strategies
        # 1. Concatenation
        # 2. Element-wise absolute difference
        # 3. Element-wise product (Hadamard product)
        combined = torch.cat([
            encoded1,
            encoded2,
            torch.abs(encoded1 - encoded2),
            encoded1 * encoded2
        ], dim=1)
        
        # Classify similarity
        similarity_score = self.classifier(combined)
        
        return similarity_score


def create_model1(vocab_size, device='cuda'):
    """
    Factory function to create Model 1.
    
    Args:
        vocab_size: Size of vocabulary
        device: Device to place model on
        
    Returns:
        Model instance
    """
    model = BiLSTMAttentionSiamese(
        vocab_size=vocab_size,
        embedding_dim=300,
        hidden_size=256,
        num_layers=2,
        dropout=0.3
    )
    
    model = model.to(device)
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel 1: BiLSTM with Attention")
    print(f"Total trainable parameters: {num_params:,}")
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing Model 1: BiLSTM with Attention")
    
    vocab_size = 10000
    batch_size = 4
    seq_len = 50
    
    # Create dummy data
    clause1 = torch.randint(0, vocab_size, (batch_size, seq_len))
    clause2 = torch.randint(0, vocab_size, (batch_size, seq_len))
    len1 = torch.randint(10, seq_len, (batch_size,))
    len2 = torch.randint(10, seq_len, (batch_size,))
    
    # Create model
    model = create_model1(vocab_size, device='cpu')
    
    # Forward pass
    output = model(clause1, clause2, len1, len2)
    
    print(f"Input shapes: clause1={clause1.shape}, clause2={clause2.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output: {output.squeeze()}")
    print("\nModel 1 test passed!")

