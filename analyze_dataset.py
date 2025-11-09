import os
import pandas as pd
from collections import Counter

# Get all CSV files
script_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(script_dir, 'Dataset')
csv_files = [f for f in os.listdir(dataset_dir) if f.endswith('.csv')]

print(f"=" * 80)
print(f"DATASET ANALYSIS")
print(f"=" * 80)
print(f"\nTotal CSV files: {len(csv_files)}")

# Analyze each file
total_rows = 0
file_stats = []
clause_types = []

for csv_file in csv_files:
    file_path = os.path.join(dataset_dir, csv_file)
    try:
        df = pd.read_csv(file_path)
        rows = len(df)
        total_rows += rows
        
        # Get clause type from filename or column
        if 'clause_type' in df.columns:
            clause_type = df['clause_type'].iloc[0] if rows > 0 else csv_file.replace('.csv', '')
        else:
            clause_type = csv_file.replace('.csv', '')
        
        clause_types.append(clause_type)
        
        file_stats.append({
            'file': csv_file,
            'rows': rows,
            'columns': list(df.columns),
            'clause_type': clause_type
        })
    except Exception as e:
        print(f"Error reading {csv_file}: {e}")

print(f"\nTotal rows across all files: {total_rows:,}")

# Show statistics
print(f"\n" + "=" * 80)
print(f"FILE STATISTICS (Top 20 by row count)")
print(f"=" * 80)
file_stats_sorted = sorted(file_stats, key=lambda x: x['rows'], reverse=True)
for i, stat in enumerate(file_stats_sorted[:20], 1):
    print(f"{i:2d}. {stat['file']:50s} | Rows: {stat['rows']:5d} | Type: {stat['clause_type']}")

# Check for unique clause types
print(f"\n" + "=" * 80)
print(f"CLAUSE TYPE ANALYSIS")
print(f"=" * 80)
clause_type_counts = Counter(clause_types)
print(f"\nUnique clause types: {len(clause_type_counts)}")
print(f"\nTop 20 most common clause types:")
for clause_type, count in clause_type_counts.most_common(20):
    print(f"  {clause_type:40s} : {count:3d} files")

# Check column structure
print(f"\n" + "=" * 80)
print(f"COLUMN STRUCTURE")
print(f"=" * 80)
all_columns = set()
for stat in file_stats:
    all_columns.update(stat['columns'])
print(f"Unique column names found: {sorted(all_columns)}")

# Sample data from a few files
print(f"\n" + "=" * 80)
print(f"SAMPLE DATA")
print(f"=" * 80)
for stat in file_stats_sorted[:3]:
    print(f"\n--- {stat['file']} ({stat['rows']} rows) ---")
    df = pd.read_csv(os.path.join(dataset_dir, stat['file']))
    print(f"Columns: {stat['columns']}")
    if len(df) > 0:
        print(f"First row clause_text (first 150 chars):")
        print(f"  {df.iloc[0]['clause_text'][:150]}...")
        if 'clause_type' in df.columns:
            print(f"Clause type: {df.iloc[0]['clause_type']}")

