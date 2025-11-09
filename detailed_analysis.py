import os
import pandas as pd
import numpy as np
from collections import Counter

script_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(script_dir, 'Dataset')
csv_files = [f for f in os.listdir(dataset_dir) if f.endswith('.csv')]

print("=" * 100)
print("COMPREHENSIVE DATASET ANALYSIS")
print("=" * 100)

# Collect statistics
file_stats = []
all_text_lengths = []
all_clause_types = []

for csv_file in csv_files:
    file_path = os.path.join(dataset_dir, csv_file)
    try:
        df = pd.read_csv(file_path)
        rows = len(df)
        
        if 'clause_text' in df.columns:
            text_lengths = df['clause_text'].str.len()
            all_text_lengths.extend(text_lengths.tolist())
        
        if 'clause_type' in df.columns:
            clause_type = df['clause_type'].iloc[0] if rows > 0 else csv_file.replace('.csv', '')
            all_clause_types.append(clause_type)
        
        file_stats.append({
            'file': csv_file,
            'rows': rows,
            'avg_text_length': text_lengths.mean() if 'clause_text' in df.columns else 0,
            'min_text_length': text_lengths.min() if 'clause_text' in df.columns else 0,
            'max_text_length': text_lengths.max() if 'clause_text' in df.columns else 0,
        })
    except Exception as e:
        print(f"Error reading {csv_file}: {e}")

# Overall Statistics
print(f"\nOVERALL STATISTICS")
print("-" * 100)
print(f"Total CSV files: {len(csv_files):,}")
print(f"Total rows: {sum(s['rows'] for s in file_stats):,}")
print(f"Unique clause types: {len(set(all_clause_types)):,}")

if all_text_lengths:
    print(f"\nTEXT LENGTH STATISTICS")
    print("-" * 100)
    print(f"Average text length: {np.mean(all_text_lengths):.1f} characters")
    print(f"Median text length: {np.median(all_text_lengths):.1f} characters")
    print(f"Min text length: {min(all_text_lengths):,} characters")
    print(f"Max text length: {max(all_text_lengths):,} characters")
    print(f"Standard deviation: {np.std(all_text_lengths):.1f} characters")

# File size distribution
print(f"\nFILE SIZE DISTRIBUTION")
print("-" * 100)
row_counts = [s['rows'] for s in file_stats]
print(f"Files with 1-100 rows: {sum(1 for r in row_counts if 1 <= r <= 100)}")
print(f"Files with 101-300 rows: {sum(1 for r in row_counts if 101 <= r <= 300)}")
print(f"Files with 301-500 rows: {sum(1 for r in row_counts if 301 <= r <= 500)}")
print(f"Files with 501+ rows: {sum(1 for r in row_counts if r > 500)}")

# Top files by size
print(f"\nTOP 15 FILES BY ROW COUNT")
print("-" * 100)
file_stats_sorted = sorted(file_stats, key=lambda x: x['rows'], reverse=True)
for i, stat in enumerate(file_stats_sorted[:15], 1):
    print(f"{i:2d}. {stat['file']:50s} | Rows: {stat['rows']:5d} | Avg length: {stat['avg_text_length']:6.0f} chars")

# Files with longest text
print(f"\nTOP 10 FILES BY AVERAGE TEXT LENGTH")
print("-" * 100)
file_stats_by_length = sorted(file_stats, key=lambda x: x['avg_text_length'], reverse=True)
for i, stat in enumerate(file_stats_by_length[:10], 1):
    print(f"{i:2d}. {stat['file']:50s} | Avg: {stat['avg_text_length']:6.0f} | Min: {stat['min_text_length']:5.0f} | Max: {stat['max_text_length']:6.0f}")

# Sample data
print(f"\nSAMPLE DATA FROM TOP 3 FILES")
print("-" * 100)
for stat in file_stats_sorted[:3]:
    print(f"\n--- {stat['file']} ({stat['rows']} rows) ---")
    df = pd.read_csv(os.path.join(dataset_dir, stat['file']))
    if len(df) > 0:
        sample_text = df.iloc[0]['clause_text']
        print(f"First row (first 200 chars):")
        print(f"  {sample_text[:200]}...")
        if len(sample_text) > 200:
            print(f"  ... (total length: {len(sample_text)} chars)")

print("\n" + "=" * 100)
print("Analysis complete!")
print("=" * 100)

