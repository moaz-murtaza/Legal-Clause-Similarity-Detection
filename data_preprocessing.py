"""
Legal Clause Similarity - Data Preprocessing
=============================================
This script loads all CSV files from the Dataset folder and creates positive
and negative pairs for training a clause similarity model.

Positive pairs: Two clauses from the same clause_type category
Negative pairs: Two clauses from different clause_type categories
"""

import os
import pandas as pd
import numpy as np
from collections import defaultdict
import pickle
from sklearn.model_selection import train_test_split
import random

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)

class LegalClauseDataProcessor:
    """
    Processes legal clause dataset and generates clause pairs for similarity detection.
    """
    
    def __init__(self, dataset_dir='Dataset', output_dir='processed_data'):
        """
        Initialize the data processor.
        
        Args:
            dataset_dir: Directory containing CSV files
            output_dir: Directory to save processed data
        """
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        self.clauses_by_type = defaultdict(list)
        self.all_clauses = []
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
    
    def load_all_clauses(self):
        """
        Load all clauses from CSV files and organize them by clause type.
        """
        print("=" * 80)
        print("Loading Legal Clause Dataset")
        print("=" * 80)
        
        csv_files = [f for f in os.listdir(self.dataset_dir) if f.endswith('.csv')]
        
        for csv_file in csv_files:
            file_path = os.path.join(self.dataset_dir, csv_file)
            try:
                df = pd.read_csv(file_path)
                
                if 'clause_text' in df.columns and 'clause_type' in df.columns:
                    for _, row in df.iterrows():
                        clause_text = str(row['clause_text']).strip()
                        clause_type = str(row['clause_type']).strip()
                        
                        # Skip empty or very short clauses
                        if len(clause_text) > 10:
                            self.clauses_by_type[clause_type].append(clause_text)
                            self.all_clauses.append({
                                'text': clause_text,
                                'type': clause_type
                            })
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
        
        print(f"Loaded {len(self.all_clauses)} clauses from {len(self.clauses_by_type)} categories")
        print(f"Average clauses per category: {len(self.all_clauses) / len(self.clauses_by_type):.1f}")
        
    def generate_pairs(self, num_pairs_per_category=500, pos_neg_ratio=1.0):
        """
        Generate positive and negative clause pairs for training.
        
        Args:
            num_pairs_per_category: Number of pairs to generate per category
            pos_neg_ratio: Ratio of positive to negative pairs (1.0 = balanced)
        
        Returns:
            List of tuples: (clause1, clause2, label)
            label = 1 for similar, 0 for dissimilar
        """
        print("\n" + "=" * 80)
        print("Generating Clause Pairs")
        print("=" * 80)
        
        pairs = []
        
        # Generate positive pairs (same category)
        print("Generating positive pairs (same clause type)...")
        for clause_type, clauses in self.clauses_by_type.items():
            if len(clauses) < 2:
                continue
            
            # Generate pairs within this category
            num_to_generate = min(num_pairs_per_category, len(clauses) * (len(clauses) - 1) // 2)
            
            for _ in range(num_to_generate):
                idx1, idx2 = random.sample(range(len(clauses)), 2)
                pairs.append((clauses[idx1], clauses[idx2], 1))
        
        num_positive = len(pairs)
        print(f"Generated {num_positive} positive pairs")
        
        # Generate negative pairs (different categories)
        print("Generating negative pairs (different clause types)...")
        num_negative_to_generate = int(num_positive * pos_neg_ratio)
        clause_types = list(self.clauses_by_type.keys())
        
        for _ in range(num_negative_to_generate):
            # Select two different clause types
            type1, type2 = random.sample(clause_types, 2)
            
            # Select random clauses from each type
            clause1 = random.choice(self.clauses_by_type[type1])
            clause2 = random.choice(self.clauses_by_type[type2])
            
            pairs.append((clause1, clause2, 0))
        
        print(f"Generated {num_negative_to_generate} negative pairs")
        print(f"Total pairs: {len(pairs)}")
        print(f"Class distribution: {num_positive} positive, {num_negative_to_generate} negative")
        
        # Shuffle pairs
        random.shuffle(pairs)
        
        return pairs
    
    def split_and_save(self, pairs, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Split pairs into train, validation, and test sets and save to disk.
        
        Args:
            pairs: List of (clause1, clause2, label) tuples
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
            test_ratio: Proportion of data for testing
        """
        print("\n" + "=" * 80)
        print("Splitting and Saving Data")
        print("=" * 80)
        
        # First split: train and temp (val + test)
        train_pairs, temp_pairs = train_test_split(
            pairs, 
            test_size=(val_ratio + test_ratio),
            random_state=42,
            stratify=[p[2] for p in pairs]  # Stratify by label
        )
        
        # Second split: val and test
        val_size_adjusted = val_ratio / (val_ratio + test_ratio)
        val_pairs, test_pairs = train_test_split(
            temp_pairs,
            test_size=(1 - val_size_adjusted),
            random_state=42,
            stratify=[p[2] for p in temp_pairs]
        )
        
        # Save to pickle files
        datasets = {
            'train': train_pairs,
            'val': val_pairs,
            'test': test_pairs
        }
        
        for name, data in datasets.items():
            filepath = os.path.join(self.output_dir, f'{name}_pairs.pkl')
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
            
            # Calculate statistics
            num_pos = sum(1 for p in data if p[2] == 1)
            num_neg = len(data) - num_pos
            
            print(f"{name.upper():5s} set: {len(data):6d} pairs "
                  f"(Pos: {num_pos:6d}, Neg: {num_neg:6d}, "
                  f"Balance: {num_pos/len(data)*100:.1f}% positive)")
        
        print(f"\nData saved to {self.output_dir}/")
        
        return train_pairs, val_pairs, test_pairs


def main():
    """
    Main function to run the data preprocessing pipeline.
    """
    print("\n" + "=" * 80)
    print("LEGAL CLAUSE SIMILARITY - DATA PREPROCESSING")
    print("=" * 80 + "\n")
    
    # Initialize processor
    processor = LegalClauseDataProcessor(
        dataset_dir='Dataset',
        output_dir='processed_data'
    )
    
    # Load all clauses
    processor.load_all_clauses()
    
    # Generate pairs (balanced positive and negative)
    # Adjust num_pairs_per_category based on your memory constraints
    pairs = processor.generate_pairs(
        num_pairs_per_category=400,  # Generate 400 pairs per category
        pos_neg_ratio=1.0  # 1:1 ratio of positive to negative
    )
    
    # Split and save
    train_pairs, val_pairs, test_pairs = processor.split_and_save(pairs)
    
    print("\n" + "=" * 80)
    print("Preprocessing Complete!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Run train_model1_bilstm_attention.py to train BiLSTM with Attention")
    print("2. Run train_model2_cnn_bilstm.py to train CNN-BiLSTM")
    print("3. Run compare_models.py to compare results")
    

if __name__ == "__main__":
    main()

