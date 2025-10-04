#!/usr/bin/env python3
"""
Example Script: Quick Start with Model Compression
Demonstrates basic usage of the compression techniques.
"""

import sys
from pathlib import Path

# Add project directory to path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

from 0154 import CompressionEngine, CompressionConfig

def main():
    """Run a quick compression experiment."""
    print("🚀 Quick Start: Model Compression Example")
    print("=" * 50)
    
    # Create a simple configuration
    config = CompressionConfig(
        pruning_ratio=0.5,
        quantization_type="dynamic",
        epochs=2,  # Reduced for quick demo
        batch_size=64,
        learning_rate=0.001
    )
    
    print(f"Configuration:")
    print(f"  - Pruning Ratio: {config.pruning_ratio}")
    print(f"  - Quantization: {config.quantization_type}")
    print(f"  - Training Epochs: {config.epochs}")
    print(f"  - Batch Size: {config.batch_size}")
    print()
    
    # Initialize compression engine
    print("Initializing compression engine...")
    engine = CompressionEngine(config)
    
    # Run compression experiment
    print("Running compression experiment...")
    print("This may take a few minutes...")
    print()
    
    try:
        results = engine.run_compression_experiment()
        
        # Display results
        print("🎯 COMPRESSION RESULTS")
        print("=" * 50)
        
        for technique, data in results.items():
            metrics = data["metrics"]
            print(f"\n{technique.upper()}:")
            print(f"  📊 Accuracy: {metrics.accuracy:.4f}")
            print(f"  💾 Model Size: {metrics.model_size_mb:.2f} MB")
            print(f"  ⚡ Inference Time: {metrics.inference_time_ms:.2f} ms")
            print(f"  📉 Compression Ratio: {metrics.compression_ratio:.2f}x")
        
        print("\n✅ Experiment completed successfully!")
        print(f"📁 Results saved to: {engine.db.db_path}")
        
        # Show compression summary
        original_size = results["original"]["metrics"].model_size_mb
        final_size = results["quantized"]["metrics"].model_size_mb
        compression_achieved = original_size / final_size
        
        print(f"\n🎉 Overall Compression: {compression_achieved:.2f}x size reduction!")
        print(f"   From {original_size:.2f} MB to {final_size:.2f} MB")
        
    except Exception as e:
        print(f"❌ Error during experiment: {e}")
        return 1
    
    print("\n" + "=" * 50)
    print("Next Steps:")
    print("1. Run 'python dashboard.py' to visualize results")
    print("2. Try 'python cli.py experiment --preset mobile_optimized'")
    print("3. Run 'python cli.py test' to verify everything works")
    print("4. Check README.md for advanced usage")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
