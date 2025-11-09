"""
Model 2: CNN-BiLSTM Siamese Network
====================================
Architecture:
- Embedding layer
- 1D Convolutional layers to extract local n-gram features
- Max pooling to capture most important features
- Bidirectional LSTM to capture sequential dependencies
- Global max/avg pooling
- Fully connected layers for similarity classification

This combines CNN's ability to extract local patterns with LSTM's
sequential modeling capability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBiLSTMEncoder(nn.Module):
    """
    Encoder combining CNN and BiLSTM for feature extraction.
    """
    
    def __init__(self, vocab_size, embedding_dim=300, num_filters=256,
                 filter_sizes=[3, 4, 5], hidden_size=128, num_layers=1, dropout=0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            num_filters: Number of filters for each filter size
            filter_sizes: List of filter sizes (e.g., [3, 4, 5] for trigrams, 4-grams, 5-grams)
            hidden_size: Size of LSTM hidden states
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(CNNBiLSTMEncoder, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Multiple CNN layers with different filter sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=fs,
                padding=fs // 2  # Keep sequence length
            )
            for fs in filter_sizes
        ])
        
        # Batch normalization for CNN outputs
        self.bn_convs = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in filter_sizes
        ])
        
        # BiLSTM after CNN
        cnn_output_size = num_filters * len(filter_sizes)
        self.lstm = nn.LSTM(
            cnn_output_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output size: hidden_size * 2 (bidirectional) * 2 (max+avg pooling)
        self.output_size = hidden_size * 2 * 2
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_ids, lengths):
        """
        Encode input sequence.
        
        Args:
            input_ids: Token indices [batch_size, seq_len]
            lengths: Actual sequence lengths [batch_size]
            
        Returns:
            Encoded representation [batch_size, output_size]
        """
        batch_size, seq_len = input_ids.size()
        
        # Embedding
        embedded = self.embedding(input_ids)  # [batch_size, seq_len, embedding_dim]
        embedded = self.dropout(embedded)
        
        # CNN expects [batch_size, channels, seq_len]
        embedded_t = embedded.transpose(1, 2)  # [batch_size, embedding_dim, seq_len]
        
        # Apply multiple CNN filters
        conv_outputs = []
        for conv, bn in zip(self.convs, self.bn_convs):
            # Convolution
            conv_out = conv(embedded_t)  # [batch_size, num_filters, seq_len]
            conv_out = bn(conv_out)
            conv_out = F.relu(conv_out)
            conv_outputs.append(conv_out)
        
        # Concatenate all filter outputs
        # [batch_size, num_filters * len(filter_sizes), seq_len]
        cnn_output = torch.cat(conv_outputs, dim=1)
        
        # Transpose back for LSTM: [batch_size, seq_len, cnn_output_size]
        cnn_output = cnn_output.transpose(1, 2)
        cnn_output = self.dropout(cnn_output)
        
        # Pack for LSTM
        packed = nn.utils.rnn.pack_padded_sequence(
            cnn_output, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM
        lstm_output, _ = self.lstm(packed)
        
        # Unpack
        lstm_output, _ = nn.utils.rnn.pad_packed_sequence(lstm_output, batch_first=True)
        # lstm_output: [batch_size, seq_len, hidden_size*2]
        
        # Apply both max and average pooling
        # Create mask for actual sequence lengths
        mask = torch.arange(seq_len, device=input_ids.device).unsqueeze(0) < lengths.unsqueeze(1)
        mask = mask.unsqueeze(-1)  # [batch_size, seq_len, 1]
        
        # Masked max pooling
        # Use -1e4 instead of -1e9 for FP16 compatibility
        masked_lstm = lstm_output.masked_fill(~mask, -1e4)
        max_pooled = torch.max(masked_lstm, dim=1)[0]  # [batch_size, hidden_size*2]
        
        # Masked average pooling
        masked_lstm_avg = lstm_output.masked_fill(~mask, 0)
        sum_pooled = torch.sum(masked_lstm_avg, dim=1)  # [batch_size, hidden_size*2]
        lengths_expanded = lengths.unsqueeze(-1).float()
        avg_pooled = sum_pooled / lengths_expanded  # [batch_size, hidden_size*2]
        
        # Concatenate max and avg pooling
        pooled = torch.cat([max_pooled, avg_pooled], dim=1)  # [batch_size, hidden_size*4]
        
        return pooled


class CNNBiLSTMSiamese(nn.Module):
    """
    Siamese Network with CNN-BiLSTM encoder for clause similarity.
    """
    
    def __init__(self, vocab_size, embedding_dim=300, num_filters=256,
                 filter_sizes=[3, 4, 5], hidden_size=128, num_layers=1, dropout=0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            num_filters: Number of CNN filters for each size
            filter_sizes: List of filter sizes
            hidden_size: Size of LSTM hidden states
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(CNNBiLSTMSiamese, self).__init__()
        
        # Shared encoder for both clauses
        self.encoder = CNNBiLSTMEncoder(
            vocab_size, embedding_dim, num_filters, filter_sizes,
            hidden_size, num_layers, dropout
        )
        
        # Classifier on top of combined representations
        # Input: [encoded1, encoded2, abs(encoded1-encoded2), encoded1*encoded2]
        encoder_output_size = self.encoder.output_size
        classifier_input_size = encoder_output_size * 4
        
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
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
        encoded1 = self.encoder(clause1, len1)  # [batch_size, encoder_output_size]
        encoded2 = self.encoder(clause2, len2)  # [batch_size, encoder_output_size]
        
        # Combine representations using multiple strategies
        # 1. Concatenation of both encodings
        # 2. Element-wise absolute difference (measures distance)
        # 3. Element-wise product/Hadamard product (measures interaction)
        combined = torch.cat([
            encoded1,
            encoded2,
            torch.abs(encoded1 - encoded2),
            encoded1 * encoded2
        ], dim=1)
        
        # Classify similarity
        similarity_score = self.classifier(combined)
        
        return similarity_score


def create_model2(vocab_size, device='cuda'):
    """
    Factory function to create Model 2.
    
    Args:
        vocab_size: Size of vocabulary
        device: Device to place model on
        
    Returns:
        Model instance
    """
    model = CNNBiLSTMSiamese(
        vocab_size=vocab_size,
        embedding_dim=300,
        num_filters=256,
        filter_sizes=[3, 4, 5],
        hidden_size=128,
        num_layers=1,
        dropout=0.3
    )
    
    model = model.to(device)
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel 2: CNN-BiLSTM")
    print(f"Total trainable parameters: {num_params:,}")
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing Model 2: CNN-BiLSTM")
    
    vocab_size = 10000
    batch_size = 4
    seq_len = 50
    
    # Create dummy data
    clause1 = torch.randint(0, vocab_size, (batch_size, seq_len))
    clause2 = torch.randint(0, vocab_size, (batch_size, seq_len))
    len1 = torch.randint(10, seq_len, (batch_size,))
    len2 = torch.randint(10, seq_len, (batch_size,))
    
    # Create model
    model = create_model2(vocab_size, device='cpu')
    
    # Forward pass
    output = model(clause1, clause2, len1, len2)
    
    print(f"Input shapes: clause1={clause1.shape}, clause2={clause2.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output: {output.squeeze()}")
    print("\nModel 2 test passed!")

