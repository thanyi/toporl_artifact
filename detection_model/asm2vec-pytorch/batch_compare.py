#!/usr/bin/env python3
"""
"""
import os
import sys
import subprocess
from pathlib import Path

def compare_functions(func1_path, func2_path, model_path, epochs=30, device='auto'):
    """Compare similarity of two functions"""
    cmd = [
        'python', 'scripts/compare.py',
        '-i1', str(func1_path),
        '-i2', str(func2_path),
        '-m', str(model_path),
        '-e', str(epochs),
        '-c', device
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        output = result.stdout.strip()
        similarity = None
        for line in output.split('\n'):
            if 'cosine similarity' in line:
                similarity = float(line.split(':')[1].strip())
                break
        return similarity, None
    except subprocess.CalledProcessError as e:
        return None, e.stderr

def batch_compare(asm_dir, model_path, output_file=None, epochs=30):
    """Batch compare all function pairs in a directory"""
    asm_path = Path(asm_dir)
    if not asm_path.exists():
        print(f"Error: directory {asm_dir} does not exist")
        return

    asm_files = sorted([f for f in asm_path.iterdir() if f.is_file()])

    if len(asm_files) < 2:
        print("Error: at least 2 function files required")
        return

    print(f"Found {len(asm_files)} function files")
    print(f"Will perform {len(asm_files) * (len(asm_files) - 1) // 2} comparisons\n")
    
    results = []
    
    for i, func1 in enumerate(asm_files):
        for func2 in asm_files[i+1:]:
            print(f"Comparing: {func1.name} vs {func2.name}...", end=' ')
            similarity, error = compare_functions(func1, func2, model_path, epochs)

            if similarity is not None:
                print(f"similarity: {similarity:.6f}")
                results.append({
                    'func1': func1.name,
                    'func2': func2.name,
                    'similarity': similarity
                })
            else:
                print(f"Error: {error}")

    if output_file:
        with open(output_file, 'w') as f:
            f.write("func1,func2,similarity\n")
            for r in results:
                f.write(f"{r['func1']},{r['func2']},{r['similarity']:.6f}\n")
        print(f"\nResults saved to: {output_file}")

    if results:
        results.sort(key=lambda x: x['similarity'], reverse=True)
        print("\nTop 10 most similar function pairs:")
        for i, r in enumerate(results[:10], 1):
            print(f"{i}. {r['func1']} vs {r['func2']}: {r['similarity']:.6f}")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch function similarity comparison')
    parser.add_argument('-d', '--dir', required=True, help='Assembly function directory')
    parser.add_argument('-m', '--model', required=True, help='Model file path')
    parser.add_argument('-o', '--output', help='Output CSV file path')
    parser.add_argument('-e', '--epochs', type=int, default=30, help='Training epochs')
    parser.add_argument('-c', '--device', default='auto', help='Device (cpu/cuda/auto)')
    
    args = parser.parse_args()
    
    batch_compare(args.dir, args.model, args.output, args.epochs)

