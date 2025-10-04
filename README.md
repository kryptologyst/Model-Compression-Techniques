# Model Compression Techniques

A comprehensive Python project demonstrating modern model compression techniques including pruning, quantization, and knowledge distillation using PyTorch. This project includes a modern web dashboard for visualization, comprehensive testing, and flexible configuration system.

## Features

### Core Compression Techniques
- **Pruning**: L1/L2 unstructured pruning, structured pruning, iterative pruning
- **Quantization**: Dynamic, static, and quantization-aware training (QAT)
- **Knowledge Distillation**: Teacher-student training with temperature scaling
- **Advanced Techniques**: Attention transfer, magnitude-based pruning

### Modern Architecture
- **Type Hints**: Full type annotations for better code maintainability
- **Error Handling**: Comprehensive error handling and validation
- **Logging**: Structured logging with configurable levels
- **Configuration System**: YAML/JSON configuration with presets
- **Mock Database**: JSON-based storage for metrics and results
- **Web Dashboard**: Interactive Dash-based visualization

### Testing & Quality
- **Unit Tests**: Comprehensive test coverage for all components
- **Integration Tests**: End-to-end testing of compression pipelines
- **Performance Tests**: Benchmarking and speed tests
- **Code Quality**: Black formatting, flake8 linting, mypy type checking

## Installation

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Quick Start
```bash
# Run basic compression experiment
python 0154.py

# Launch web dashboard
python dashboard.py

# Run tests
pytest test_compression.py -v
```

## Usage

### Basic Usage

```python
from 0154 import CompressionEngine, CompressionConfig

# Create configuration
config = CompressionConfig(
    pruning_ratio=0.5,
    quantization_type="dynamic",
    epochs=5
)

# Initialize engine
engine = CompressionEngine(config)

# Run compression experiment
results = engine.run_compression_experiment()
```

### Advanced Configuration

```python
from config import ConfigManager, ExperimentConfig

# Load preset configuration
config_manager = ConfigManager()
config = config_manager.create_preset_config("mobile_optimized")

# Or create custom configuration
config = ExperimentConfig(
    name="custom_experiment",
    strategy=CompressionStrategy.ALL_TECHNIQUES,
    pruning_config=PruningConfig(
        method=PruningMethod.L1_UNSTRUCTURED,
        ratio=0.6,
        iterative_pruning=True
    )
)
```

### Web Dashboard

Launch the interactive dashboard:
```bash
python dashboard.py
```

Then open your browser to `http://localhost:8050` to:
- Visualize compression results
- Compare different techniques
- Run new experiments
- Export results

## Compression Techniques

### 1. Pruning
Removes less important weights to reduce model size:

```python
# Apply L1 unstructured pruning
pruned_model = engine.apply_pruning(model, pruning_ratio=0.5)

# Apply structured pruning
pruned_model = engine.apply_pruning(model, pruning_ratio=0.3, structured=True)
```

**Benefits:**
- Reduces model size by 50-90%
- Maintains accuracy with proper fine-tuning
- Faster inference on CPU

### 2. Quantization
Reduces precision of weights and activations:

```python
# Dynamic quantization
quantized_model = engine.apply_quantization(model, quant_type="dynamic")

# Static quantization with calibration
quantized_model = engine.apply_quantization(model, quant_type="static")
```

**Benefits:**
- 4x reduction in model size (float32 → int8)
- Faster inference on specialized hardware
- Minimal accuracy loss

### 3. Knowledge Distillation
Trains a smaller student model using a larger teacher:

```python
# Apply knowledge distillation
student_model = engine.apply_knowledge_distillation(
    teacher_model, train_loader,
    temperature=3.0, alpha=0.7
)
```

**Benefits:**
- Smaller model with comparable accuracy
- Transfer of learned representations
- Better generalization

## 🔧 Configuration System

### Preset Configurations

The project includes several preset configurations:

- **`aggressive_compression`**: Maximum size reduction
- **`balanced_compression`**: Balanced accuracy and size
- **`accuracy_preserving`**: Minimal compression
- **`mobile_optimized`**: Optimized for mobile deployment

### Custom Configuration

Create custom configurations using YAML or JSON:

```yaml
name: "custom_experiment"
description: "Custom compression experiment"
strategy: "all_techniques"

model_config:
  hidden_sizes: [256, 128, 64]
  dropout: 0.2

training_config:
  epochs: 10
  batch_size: 64
  learning_rate: 0.001

pruning_config:
  method: "l1_unstructured"
  ratio: 0.5
  iterative_pruning: true

quantization_config:
  method: "dynamic"
  dtype: "qint8"

distillation_config:
  temperature: 3.0
  alpha: 0.7
  student_hidden_sizes: [128, 64]
```

## Results and Metrics

The system tracks comprehensive metrics:

- **Accuracy**: Model performance on test set
- **Model Size**: Size in MB
- **Inference Time**: Average inference time in ms
- **Compression Ratio**: Size reduction factor
- **Memory Usage**: Peak memory consumption

### Example Results

```
COMPRESSION EXPERIMENT RESULTS
============================================================

ORIGINAL:
  Accuracy: 0.9823
  Model Size: 2.45 MB
  Inference Time: 15.23 ms
  Compression Ratio: 1.00x

PRUNED:
  Accuracy: 0.9789
  Model Size: 1.23 MB
  Inference Time: 12.45 ms
  Compression Ratio: 1.99x

QUANTIZED:
  Accuracy: 0.9765
  Model Size: 0.61 MB
  Inference Time: 8.92 ms
  Compression Ratio: 4.02x

DISTILLED:
  Accuracy: 0.9743
  Model Size: 0.89 MB
  Inference Time: 10.34 ms
  Compression Ratio: 2.75x
```

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
pytest test_compression.py -v

# Run with coverage
pytest test_compression.py --cov=0154 --cov-report=html

# Run specific test categories
pytest test_compression.py::TestCompressionEngine -v
pytest test_compression.py::TestIntegration -v
```

### Test Categories

- **Unit Tests**: Individual component testing
- **Integration Tests**: End-to-end pipeline testing
- **Performance Tests**: Speed and memory benchmarks
- **Error Handling**: Edge cases and error conditions

## 📁 Project Structure

```
0154_Model_compression_techniques/
├── 0154.py                 # Main compression engine
├── dashboard.py            # Web dashboard
├── config.py              # Configuration system
├── test_compression.py     # Comprehensive tests
├── requirements.txt       # Dependencies
├── README.md             # This file
├── model_metrics.json    # Results database
├── compression.log       # Log file
└── models/               # Saved models
```

## API Reference

### CompressionEngine

Main class for running compression experiments.

```python
class CompressionEngine:
    def __init__(self, config: CompressionConfig)
    def load_data(self) -> Tuple[DataLoader, DataLoader]
    def train_model(self, model: nn.Module, train_loader: DataLoader) -> nn.Module
    def evaluate_model(self, model: nn.Module, test_loader: DataLoader) -> Tuple[float, float]
    def apply_pruning(self, model: nn.Module, pruning_ratio: float) -> nn.Module
    def apply_quantization(self, model: nn.Module, quant_type: str) -> nn.Module
    def apply_knowledge_distillation(self, teacher_model: nn.Module, train_loader: DataLoader) -> nn.Module
    def run_compression_experiment(self) -> Dict[str, Any]
```

### MockDatabase

JSON-based database for storing metrics.

```python
class MockDatabase:
    def __init__(self, db_path: str)
    def insert_metrics(self, metrics: ModelMetrics) -> None
    def get_all_metrics(self) -> List[Dict]
    def get_metrics_by_technique(self, technique: str) -> List[Dict]
```

### ConfigManager

Configuration management system.

```python
class ConfigManager:
    def __init__(self, config_path: Optional[str])
    def load_config(self, config_path: str) -> ExperimentConfig
    def save_config(self, config: ExperimentConfig, config_path: str) -> None
    def create_preset_config(self, preset_name: str) -> ExperimentConfig
    def validate_config(self, config: ExperimentConfig) -> List[str]
```

## Advanced Usage

### Custom Compression Pipeline

```python
# Create custom compression pipeline
def custom_compression_pipeline(model, config):
    # Step 1: Train original model
    trained_model = engine.train_model(model, train_loader)
    
    # Step 2: Apply iterative pruning
    for i in range(3):
        pruned_model = engine.apply_pruning(trained_model, 0.2)
        pruned_model = engine.train_model(pruned_model, train_loader, epochs=2)
    
    # Step 3: Apply quantization
    quantized_model = engine.apply_quantization(pruned_model)
    
    # Step 4: Knowledge distillation
    student_model = engine.apply_knowledge_distillation(trained_model, train_loader)
    
    return {
        'original': trained_model,
        'pruned': pruned_model,
        'quantized': quantized_model,
        'distilled': student_model
    }
```

### Batch Experiments

```python
# Run multiple experiments with different configurations
configs = [
    CompressionConfig(pruning_ratio=0.3),
    CompressionConfig(pruning_ratio=0.5),
    CompressionConfig(pruning_ratio=0.7)
]

results = []
for config in configs:
    engine = CompressionEngine(config)
    result = engine.run_compression_experiment()
    results.append(result)
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Clone repository
git clone <repository-url>
cd 0154_Model_compression_techniques

# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black flake8 mypy

# Run code formatting
black .

# Run linting
flake8 .

# Run type checking
mypy .

# Run tests
pytest test_compression.py -v
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- MNIST dataset creators
- Dash team for the interactive dashboard framework
- The open-source community for various compression techniques

## References

1. Han, S., et al. "Deep compression: Compressing deep neural networks with pruning, trained quantization and huffman coding." ICLR 2016.
2. Jacob, B., et al. "Quantization and training of neural networks for efficient integer-arithmetic-only inference." CVPR 2018.
3. Hinton, G., et al. "Distilling the knowledge in a neural network." NIPS 2014.
4. LeCun, Y., et al. "Gradient-based learning applied to document recognition." Proceedings of the IEEE 1998.

## Related Projects

- [PyTorch Model Optimization](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [Neural Network Compression](https://github.com/microsoft/NeuralNetworkCompression)
- [Model Compression Toolkit](https://github.com/NervanaSystems/distiller)


# Model-Compression-Techniques
