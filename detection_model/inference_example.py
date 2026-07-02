#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""


    python3 inference_example.py --checkpoint-dir experiments/output/last_run \
                                 --i2v-dir data/i2v \
                                 --binary /bin/ls \
                                 --address 0x401000
    
    python3 inference_example.py --checkpoint-dir experiments/output/last_run \
                                 --i2v-dir data/i2v \
                                 --binary program.o \
                                 --address 0x100000F30
"""

import sys
import os
import numpy as np
import tensorflow as tf
from argparse import ArgumentParser

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
SAFE_PATH = os.path.join(BASE_PATH, "SAFE")
sys.path.insert(0, SAFE_PATH)
NEURAL_NETWORK_PATH = os.path.join(SAFE_PATH, "neural_network")
sys.path.insert(0, NEURAL_NETWORK_PATH)

from neural_network.SAFE_model import modelSAFE
from asm_embedding.FunctionAnalyzerRadare import RadareFunctionAnalyzer
from asm_embedding.FunctionNormalizer import FunctionNormalizer
from asm_embedding.InstructionsConverter import InstructionsConverter


class SAFEInferenceSession:
    """Manages a SAFE model inference session with support for reuse and GPU acceleration"""
    
    def __init__(self, checkpoint_dir, i2v_dir, use_gpu=True, gpu_memory_fraction=0.5):
        self.checkpoint_dir = checkpoint_dir
        self.i2v_dir = i2v_dir
        self.session = None
        self.network = None
        self.embedding_tensor = None
        self.x_1_tensor = None
        self.lengths_1_tensor = None
        self.converter = None
        self.normalizer = None
        self.use_gpu = use_gpu
        self.gpu_memory_fraction = gpu_memory_fraction
        self._initialized = False
    
    def _initialize(self):
        """Lazy initialization, only loads model on first use"""
        if self._initialized:
            return
        
        print("[+] Initializing SAFE inference session...")
        if self.use_gpu:
            print("  ✓ GPU acceleration enabled")
        
        self.converter = InstructionsConverter(os.path.join(self.i2v_dir, "word2id.json"))
        self.normalizer = FunctionNormalizer(max_instruction=150)
        
        print(f"[+] Loading model: {self.checkpoint_dir}")
        self.session, self.network = modelSAFE.load_model(
            self.checkpoint_dir, 
            use_gpu=self.use_gpu,
            gpu_memory_fraction=self.gpu_memory_fraction
        )
        
        graph = self.session.graph
        try:
            self.embedding_tensor = graph.get_tensor_by_name("Embedding1/dense/BiasAdd:0")
            self.x_1_tensor = self.network.x_1
            self.lengths_1_tensor = self.network.len_1
        except KeyError:
            print("  ✗ Cannot find embedding tensor")
            self.close()
            raise
        
        self._initialized = True
    
    def get_embedding(self, instructions_list, verbose=False):
        """
        
        
        """
        self._initialize()
        
        if verbose:
            print("[Step] Converting instruction sequence...")
        converted_instructions = self.converter.convert_to_ids(instructions_list)
        instructions, length = self.normalizer.normalize_functions([converted_instructions])
        
        if verbose:
            print(f"  Instructions: {length[0]}")
            print("[Step] Generating embedding...")
        
        embedding = self.session.run(
            self.embedding_tensor,
            feed_dict={
                self.x_1_tensor: instructions,
                self.lengths_1_tensor: length
            }
        )
        
        embedding = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
        
        if verbose:
            print(f"  ✓ Embedding dimensions: {embedding.shape}")
        
        return embedding[0]
    
    def get_embeddings_batch(self, instructions_list_batch, verbose=False):
        """
        
        
        """
        self._initialize()
        
        if verbose:
            print(f"[Step] Batch processing {len(instructions_list_batch)} functions...")
        
        converted_batch = [self.converter.convert_to_ids(inst) for inst in instructions_list_batch]
        instructions, lengths = self.normalizer.normalize_functions(converted_batch)
        
        if verbose:
            print(f"  Batch size: {len(instructions_list_batch)}")
            print("[Step] Generating embeddings in batch...")
        
        embeddings = self.session.run(
            self.embedding_tensor,
            feed_dict={
                self.x_1_tensor: instructions,
                self.lengths_1_tensor: lengths
            }
        )
        
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        if verbose:
            print(f"  ✓ Embedding dimensions: {embeddings.shape}")
        
        return embeddings
    
    def close(self):
        """Close session"""
        if self.session is not None:
            self.session.close()
            self.session = None
            self._initialized = False
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def load_embedding_matrix(embedder_folder):
    """Load i2v embedding matrix"""
    matrix_file = 'embedding_matrix.npy'
    matrix_path = os.path.join(embedder_folder, matrix_file)
    if os.path.isfile(matrix_path):
        print(f'[+] Loading embedding matrix: {matrix_path}')
        with open(matrix_path, 'rb') as f:
            return np.float32(np.load(f))
    else:
        print(f'[!] Embedding matrix not found: {matrix_path}')
        sys.exit(-1)


def get_function_instructions(binary_file, function_address):
    """Extract function instruction list from binary file"""
    if isinstance(function_address, str):
        function_address = int(function_address, 16)
    
    analyzer = RadareFunctionAnalyzer(binary_file, use_symbol=False, depth=0)
    try:
        functions = analyzer.analyze()
        for function in functions:
            if functions[function]['address'] == function_address:
                return functions[function]['filtered_instructions']
        return None
    finally:
        analyzer.close()


def get_function_embedding_from_checkpoint(checkpoint_dir, i2v_dir, binary_file, function_address, use_gpu=True):
    """
    
    
    
    """
    print("=" * 80)
    print("SAFE Inference Mode - Using Checkpoint Model (Optimized)")
    print("=" * 80)
    
    print(f"\n[Step 1] Analyzing binary: {binary_file}")
    instructions_list = get_function_instructions(binary_file, function_address)
    if instructions_list is None:
        addr_int = int(function_address, 16) if isinstance(function_address, str) else function_address
        print(f"  ✗ Function not found at address: 0x{addr_int:X}")
        return None
    addr_int = int(function_address, 16) if isinstance(function_address, str) else function_address
    print(f"  ✓ Function found at address: 0x{addr_int:X}")
    
    print(f"\n[Step 2] Generating embedding...")
    with SAFEInferenceSession(checkpoint_dir, i2v_dir, use_gpu=use_gpu) as sess:
        embedding = sess.get_embedding(instructions_list, verbose=True)
    
    print(f"  Embedding: {embedding[:10]}... (first 10 dims)")
    
    return embedding


def get_functions_from_binary(binary_file, addresses):
    """Extract instruction lists for multiple functions from a binary (optimization: analyze once)"""
    if isinstance(addresses, (int, str)):
        addresses = [addresses]
    addresses = [int(addr, 16) if isinstance(addr, str) else addr for addr in addresses]

    def _resolve(analyzer, addrs):
        if hasattr(analyzer, "analyze_addrs"):
            functions = analyzer.analyze_addrs(addrs)
        else:
            functions = analyzer.analyze()
        results = []
        for addr in addrs:
            instr = None
            for function in functions:
                if functions[function].get('address') == addr:
                    instr = functions[function].get('filtered_instructions')
                    break
            results.append(instr)
        return results

    analyzer = RadareFunctionAnalyzer(binary_file, use_symbol=False, depth=0)
    try:
        results = _resolve(analyzer, addresses)
    finally:
        analyzer.close()

    if any(r is None for r in results):
        analyzer = RadareFunctionAnalyzer(binary_file, use_symbol=True, depth=0)
        try:
            fallback = _resolve(analyzer, addresses)
        finally:
            analyzer.close()
        results = [r if r is not None else fallback[i] for i, r in enumerate(results)]

    return results


def compare_functions(checkpoint_dir, i2v_dir, binary1, addr1, binary2, addr2, use_gpu=True):
    """Compare similarity of two functions (optimized: batch processing and analysis reuse)"""
    print("\n" + "=" * 80)
    print("Function Similarity Comparison (Optimized)")
    print("=" * 80)
    
    print(f"\n[Step 1] Analyzing binary files...")
    if os.path.abspath(binary1) == os.path.abspath(binary2):
        print(f"  file: {binary1} (both functions from same file)")
        instructions_list = get_functions_from_binary(binary1, [addr1, addr2])
        instructions1, instructions2 = instructions_list[0], instructions_list[1]
    else:
        print(f"  file 1: {binary1}")
        instructions1 = get_function_instructions(binary1, addr1)
        print(f"  file 2: {binary2}")
        instructions2 = get_function_instructions(binary2, addr2)
    
    if instructions1 is None:
        addr1_int = int(addr1, 16) if isinstance(addr1, str) else addr1
        print(f"  ✗ Function 1 not found at address: 0x{addr1_int:X}")
        return None
    print(f"  ✓ Function 1 found at address: 0x{int(addr1, 16) if isinstance(addr1, str) else addr1:X}")
    
    if instructions2 is None:
        addr2_int = int(addr2, 16) if isinstance(addr2, str) else addr2
        print(f"  ✗ Function 2 not found at address: 0x{addr2_int:X}")
        return None
    print(f"  ✓ Function 2 found at address: 0x{int(addr2, 16) if isinstance(addr2, str) else addr2:X}")
    
    print(f"\n[Step 2] Generating embeddings (batch)...")
    with SAFEInferenceSession(checkpoint_dir, i2v_dir, use_gpu=use_gpu) as sess:
        embeddings = sess.get_embeddings_batch([instructions1, instructions2], verbose=True)
        emb1, emb2 = embeddings[0], embeddings[1]
    
    similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    print("\n" + "=" * 80)
    print("Similarity Results")
    print("=" * 80)
    print(f"Function 1: {binary1} @ 0x{int(addr1, 16) if isinstance(addr1, str) else addr1:X}")
    print(f"Function 2: {binary2} @ 0x{int(addr2, 16) if isinstance(addr2, str) else addr2:X}")
    print(f"Cosine similarity: {similarity:.4f}")
    print("=" * 80)
    
    return similarity


if __name__ == '__main__':
    parser = ArgumentParser(description="SAFE Checkpoint Model Inference Tool")
    
    parser.add_argument("--checkpoint-dir", required=True,
                       help="Checkpoint model directory (e.g., experiments/output/last_run)")
    parser.add_argument("--i2v-dir", default="data/i2v",
                       help="i2v model directory (default: data/i2v)")
    
    parser.add_argument("--binary", 
                       help="Binary file path (supports ELF/PE/Mach-O and more, e.g. /bin/ls, program.o, program.exe)")
    parser.add_argument("--address", help="Function address (hex, e.g. 0x401000)")
    
    parser.add_argument("--compare", action="store_true",
                       help="Compare similarity of two functions")
    parser.add_argument("--binary1", help="First binary file path")
    parser.add_argument("--addr1", help="First function address (hex)")
    parser.add_argument("--binary2", help="Second binary file path")
    parser.add_argument("--addr2", help="Second function address (hex)")
    
    parser.add_argument("--no-gpu", action="store_true",
                       help="Disable GPU acceleration (enabled by default)")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.5,
                       help="GPU memory usage fraction (default: 0.5)")
    
    args = parser.parse_args()
    
    if not os.path.isabs(args.checkpoint_dir):
        args.checkpoint_dir = os.path.join(SAFE_PATH, args.checkpoint_dir)
    if not os.path.isabs(args.i2v_dir):
        args.i2v_dir = os.path.join(SAFE_PATH, args.i2v_dir)
    
    use_gpu = not args.no_gpu
    
    if args.compare:
        if not all([args.binary1, args.addr1, args.binary2, args.addr2]):
            print("[!] Compare mode requires --binary1, --addr1, --binary2, --addr2")
            sys.exit(1)
        compare_functions(
            args.checkpoint_dir, args.i2v_dir,
            args.binary1, args.addr1,
            args.binary2, args.addr2,
            use_gpu=use_gpu
        )
    else:
        if not all([args.binary, args.address]):
            print("[!] --binary and --address are required")
            sys.exit(1)
        get_function_embedding_from_checkpoint(
            args.checkpoint_dir, args.i2v_dir,
            args.binary, args.address,
            use_gpu=use_gpu
        )
