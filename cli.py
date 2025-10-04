#!/usr/bin/env python3
"""
Command Line Interface for Model Compression Techniques
Provides easy access to all compression functionality from the command line.
"""

import argparse
import sys
import os
from pathlib import Path
import logging

# Add project directory to path
project_dir = Path(__file__).parent
sys.path.insert(0, str(project_dir))

from 0154 import CompressionEngine, CompressionConfig
from config import ConfigManager
from dashboard import CompressionDashboard

def setup_logging(level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('compression.log'),
            logging.StreamHandler()
        ]
    )

def run_experiment(args):
    """Run compression experiment."""
    print("🧠 Starting Model Compression Experiment...")
    
    # Create configuration
    if args.config:
        config_manager = ConfigManager()
        config = config_manager.load_config(args.config)
    elif args.preset:
        config_manager = ConfigManager()
        config = config_manager.create_preset_config(args.preset)
    else:
        config = CompressionConfig(
            pruning_ratio=args.pruning_ratio,
            quantization_type=args.quantization_type,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate
        )
    
    # Initialize engine
    engine = CompressionEngine(config)
    
    # Run experiment
    results = engine.run_compression_experiment()
    
    # Print results
    print("\n" + "="*60)
    print("COMPRESSION EXPERIMENT RESULTS")
    print("="*60)
    
    for technique, data in results.items():
        metrics = data["metrics"]
        print(f"\n{technique.upper()}:")
        print(f"  Accuracy: {metrics.accuracy:.4f}")
        print(f"  Model Size: {metrics.model_size_mb:.2f} MB")
        print(f"  Inference Time: {metrics.inference_time_ms:.2f} ms")
        print(f"  Compression Ratio: {metrics.compression_ratio:.2f}x")
    
    print(f"\nAll results saved to database: {engine.db.db_path}")
    print("="*60)

def launch_dashboard(args):
    """Launch web dashboard."""
    print("🚀 Launching Model Compression Dashboard...")
    print(f"Dashboard will be available at: http://localhost:{args.port}")
    print("Press Ctrl+C to stop the dashboard")
    
    dashboard = CompressionDashboard()
    dashboard.run(debug=args.debug, port=args.port)

def run_tests(args):
    """Run test suite."""
    print("🧪 Running Test Suite...")
    
    import subprocess
    cmd = ["pytest", "test_compression.py"]
    
    if args.verbose:
        cmd.append("-v")
    
    if args.coverage:
        cmd.extend(["--cov=0154", "--cov-report=html"])
    
    if args.specific:
        cmd.extend(["-k", args.specific])
    
    try:
        subprocess.run(cmd, check=True)
        print("✅ All tests passed!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Tests failed with exit code {e.returncode}")
        sys.exit(1)

def create_config(args):
    """Create configuration file."""
    print("⚙️ Creating Configuration File...")
    
    config_manager = ConfigManager()
    
    if args.preset:
        config = config_manager.create_preset_config(args.preset)
    else:
        config = config_manager.create_default_config()
    
    # Override with command line arguments
    if args.pruning_ratio:
        config.pruning_config.ratio = args.pruning_ratio
    if args.epochs:
        config.training_config.epochs = args.epochs
    if args.batch_size:
        config.training_config.batch_size = args.batch_size
    
    # Save configuration
    config_manager.save_config(config, args.output, args.format)
    print(f"✅ Configuration saved to {args.output}")

def list_presets(args):
    """List available preset configurations."""
    print("📋 Available Preset Configurations:")
    print()
    
    presets = {
        "aggressive_compression": "Maximum size reduction with aggressive pruning and quantization",
        "balanced_compression": "Balanced compression maintaining good accuracy",
        "accuracy_preserving": "Minimal compression to preserve accuracy",
        "mobile_optimized": "Optimized for mobile deployment with structured pruning"
    }
    
    for preset, description in presets.items():
        print(f"  • {preset}: {description}")
    
    print("\nUsage: python cli.py experiment --preset <preset_name>")

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Model Compression Techniques CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run basic experiment
  python cli.py experiment

  # Run with custom parameters
  python cli.py experiment --pruning-ratio 0.7 --epochs 10

  # Use preset configuration
  python cli.py experiment --preset mobile_optimized

  # Launch dashboard
  python cli.py dashboard

  # Run tests
  python cli.py test --verbose --coverage

  # Create configuration file
  python cli.py config --preset balanced_compression --output config.yaml
        """
    )
    
    parser.add_argument('--log-level', default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Set logging level')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Experiment command
    exp_parser = subparsers.add_parser('experiment', help='Run compression experiment')
    exp_parser.add_argument('--config', help='Configuration file path')
    exp_parser.add_argument('--preset', help='Preset configuration name')
    exp_parser.add_argument('--pruning-ratio', type=float, default=0.5,
                          help='Pruning ratio (0.0-1.0)')
    exp_parser.add_argument('--quantization-type', default='dynamic',
                          choices=['dynamic', 'static', 'qat'],
                          help='Quantization type')
    exp_parser.add_argument('--epochs', type=int, default=5,
                          help='Number of training epochs')
    exp_parser.add_argument('--batch-size', type=int, default=64,
                          help='Batch size for training')
    exp_parser.add_argument('--learning-rate', type=float, default=0.001,
                          help='Learning rate')
    
    # Dashboard command
    dash_parser = subparsers.add_parser('dashboard', help='Launch web dashboard')
    dash_parser.add_argument('--port', type=int, default=8050,
                           help='Port for dashboard')
    dash_parser.add_argument('--debug', action='store_true',
                           help='Run in debug mode')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Run test suite')
    test_parser.add_argument('--verbose', '-v', action='store_true',
                           help='Verbose output')
    test_parser.add_argument('--coverage', action='store_true',
                           help='Generate coverage report')
    test_parser.add_argument('--specific', help='Run specific test pattern')
    
    # Config command
    config_parser = subparsers.add_parser('config', help='Create configuration file')
    config_parser.add_argument('--preset', help='Preset configuration name')
    config_parser.add_argument('--output', default='config.yaml',
                             help='Output file path')
    config_parser.add_argument('--format', default='yaml',
                             choices=['yaml', 'json'],
                             help='Output format')
    config_parser.add_argument('--pruning-ratio', type=float,
                             help='Pruning ratio')
    config_parser.add_argument('--epochs', type=int,
                             help='Number of epochs')
    config_parser.add_argument('--batch-size', type=int,
                             help='Batch size')
    
    # List presets command
    subparsers.add_parser('list-presets', help='List available preset configurations')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Execute command
    if args.command == 'experiment':
        run_experiment(args)
    elif args.command == 'dashboard':
        launch_dashboard(args)
    elif args.command == 'test':
        run_tests(args)
    elif args.command == 'config':
        create_config(args)
    elif args.command == 'list-presets':
        list_presets(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
