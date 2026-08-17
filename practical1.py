import pandas as pd

# 1. Set your file name here
input_filename = "ML Lab dataset.csv"
output_filename = "ML Lab dataset_output.csv"

# 2. Import your data
try:
    df = pd.read_csv(input_filename)
    print(f"--- [Success] Imported: {input_filename} ---")
    
    # Display basic information about your dataset
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    print("--- First 5 Rows ---")
    print(df.head())
    
    # 3. Export a copy of your data to a new file
    df.to_csv(output_filename, index=False)
    print(f"\n[Success] Data exported to '{output_filename}'")

except FileNotFoundError:
    print(f"Error: Could not find the file '{input_filename}'.")
    print("Please make sure the file is in the same folder as this script.")
