"""
Advanced Configuration System for Model Compression
Supports multiple compression strategies and hyperparameter tuning.
"""

import json
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class CompressionStrategy(Enum):
    """Available compression strategies."""
    PRUNING_ONLY = "pruning_only"
    QUANTIZATION_ONLY = "quantization_only"
    DISTILLATION_ONLY = "distillation_only"
    PRUNING_QUANTIZATION = "pruning_quantization"
    PRUNING_DISTILLATION = "pruning_distillation"
    QUANTIZATION_DISTILLATION = "quantization_distillation"
    ALL_TECHNIQUES = "all_techniques"
    CUSTOM = "custom"

class PruningMethod(Enum):
    """Available pruning methods."""
    L1_UNSTRUCTURED = "l1_unstructured"
    L2_UNSTRUCTURED = "l2_unstructured"
    RANDOM_UNSTRUCTURED = "random_unstructured"
    STRUCTURED = "structured"
    MAGNITUDE_BASED = "magnitude_based"

class QuantizationMethod(Enum):
    """Available quantization methods."""
    DYNAMIC = "dynamic"
    STATIC = "static"
    QAT = "qat"  # Quantization Aware Training
    POST_TRAINING = "post_training"

@dataclass
class PruningConfig:
    """Configuration for pruning techniques."""
    method: PruningMethod = PruningMethod.L1_UNSTRUCTURED
    ratio: float = 0.5
    structured: bool = False
    global_pruning: bool = False
    iterative_pruning: bool = False
    iterations: int = 3
    fine_tune_epochs: int = 2

@dataclass
class QuantizationConfig:
    """Configuration for quantization techniques."""
    method: QuantizationMethod = QuantizationMethod.DYNAMIC
    dtype: str = "qint8"
    calibration_samples: int = 100
    symmetric: bool = True
    per_channel: bool = False
    observer_type: str = "minmax"

@dataclass
class DistillationConfig:
    """Configuration for knowledge distillation."""
    temperature: float = 3.0
    alpha: float = 0.7
    beta: float = 0.3
    student_hidden_sizes: List[int] = field(default_factory=lambda: [128, 64])
    student_dropout: float = 0.1
    distillation_epochs: int = 5
    use_attention_transfer: bool = False

@dataclass
class TrainingConfig:
    """Configuration for model training."""
    epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    scheduler: str = "step"
    scheduler_params: Dict[str, Any] = field(default_factory=lambda: {"step_size": 2, "gamma": 0.7})
    early_stopping: bool = True
    patience: int = 3
    gradient_clipping: bool = False
    max_grad_norm: float = 1.0

@dataclass
class ModelConfig:
    """Configuration for model architecture."""
    input_size: int = 784
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 128])
    num_classes: int = 10
    dropout: float = 0.2
    activation: str = "relu"
    use_batch_norm: bool = False
    use_residual: bool = False

@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    name: str = "compression_experiment"
    description: str = ""
    strategy: CompressionStrategy = CompressionStrategy.ALL_TECHNIQUES
    model_config: ModelConfig = field(default_factory=ModelConfig)
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    pruning_config: PruningConfig = field(default_factory=PruningConfig)
    quantization_config: QuantizationConfig = field(default_factory=QuantizationConfig)
    distillation_config: DistillationConfig = field(default_factory=DistillationConfig)
    device: str = "auto"
    seed: int = 42
    save_models: bool = True
    save_path: str = "./models"
    log_level: str = "INFO"
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None

class ConfigManager:
    """Manager for handling configuration files and validation."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = Path(config_path) if config_path else None
        self.config: Optional[ExperimentConfig] = None
    
    def load_config(self, config_path: str) -> ExperimentConfig:
        """Load configuration from file."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        try:
            with open(config_path, 'r') as f:
                if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                    config_dict = yaml.safe_load(f)
                elif config_path.suffix.lower() == '.json':
                    config_dict = json.load(f)
                else:
                    raise ValueError(f"Unsupported config file format: {config_path.suffix}")
            
            self.config = self._dict_to_config(config_dict)
            logger.info(f"Loaded configuration from {config_path}")
            return self.config
            
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise
    
    def save_config(self, config: ExperimentConfig, config_path: str, format: str = "yaml") -> None:
        """Save configuration to file."""
        config_path = Path(config_path)
        config_dict = asdict(config)
        
        try:
            with open(config_path, 'w') as f:
                if format.lower() == 'yaml':
                    yaml.dump(config_dict, f, default_flow_style=False, indent=2)
                elif format.lower() == 'json':
                    json.dump(config_dict, f, indent=2)
                else:
                    raise ValueError(f"Unsupported format: {format}")
            
            logger.info(f"Saved configuration to {config_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
            raise
    
    def create_default_config(self) -> ExperimentConfig:
        """Create a default configuration."""
        return ExperimentConfig()
    
    def create_preset_config(self, preset_name: str) -> ExperimentConfig:
        """Create configuration from preset."""
        presets = {
            "aggressive_compression": ExperimentConfig(
                name="aggressive_compression",
                description="Aggressive compression for maximum size reduction",
                strategy=CompressionStrategy.ALL_TECHNIQUES,
                pruning_config=PruningConfig(
                    method=PruningMethod.L1_UNSTRUCTURED,
                    ratio=0.8,
                    iterative_pruning=True,
                    iterations=5
                ),
                quantization_config=QuantizationConfig(
                    method=QuantizationMethod.STATIC,
                    dtype="qint8"
                ),
                distillation_config=DistillationConfig(
                    temperature=4.0,
                    alpha=0.8,
                    student_hidden_sizes=[64, 32]
                )
            ),
            "balanced_compression": ExperimentConfig(
                name="balanced_compression",
                description="Balanced compression maintaining good accuracy",
                strategy=CompressionStrategy.ALL_TECHNIQUES,
                pruning_config=PruningConfig(
                    method=PruningMethod.L1_UNSTRUCTURED,
                    ratio=0.5
                ),
                quantization_config=QuantizationConfig(
                    method=QuantizationMethod.DYNAMIC,
                    dtype="qint8"
                ),
                distillation_config=DistillationConfig(
                    temperature=3.0,
                    alpha=0.7,
                    student_hidden_sizes=[128, 64]
                )
            ),
            "accuracy_preserving": ExperimentConfig(
                name="accuracy_preserving",
                description="Minimal compression to preserve accuracy",
                strategy=CompressionStrategy.PRUNING_QUANTIZATION,
                pruning_config=PruningConfig(
                    method=PruningMethod.L2_UNSTRUCTURED,
                    ratio=0.2
                ),
                quantization_config=QuantizationConfig(
                    method=QuantizationMethod.DYNAMIC,
                    dtype="qint8"
                )
            ),
            "mobile_optimized": ExperimentConfig(
                name="mobile_optimized",
                description="Optimized for mobile deployment",
                strategy=CompressionStrategy.ALL_TECHNIQUES,
                model_config=ModelConfig(
                    hidden_sizes=[128, 64],
                    dropout=0.1
                ),
                pruning_config=PruningConfig(
                    method=PruningMethod.STRUCTURED,
                    ratio=0.6,
                    structured=True
                ),
                quantization_config=QuantizationConfig(
                    method=QuantizationMethod.STATIC,
                    dtype="qint8",
                    per_channel=True
                ),
                distillation_config=DistillationConfig(
                    temperature=2.0,
                    alpha=0.6,
                    student_hidden_sizes=[64, 32]
                )
            )
        }
        
        if preset_name not in presets:
            raise ValueError(f"Unknown preset: {preset_name}. Available presets: {list(presets.keys())}")
        
        return presets[preset_name]
    
    def validate_config(self, config: ExperimentConfig) -> List[str]:
        """Validate configuration and return list of issues."""
        issues = []
        
        # Validate pruning ratio
        if not 0 < config.pruning_config.ratio < 1:
            issues.append(f"Pruning ratio must be between 0 and 1, got {config.pruning_config.ratio}")
        
        # Validate distillation parameters
        if not 0 < config.distillation_config.alpha < 1:
            issues.append(f"Distillation alpha must be between 0 and 1, got {config.distillation_config.alpha}")
        
        if config.distillation_config.temperature <= 0:
            issues.append(f"Distillation temperature must be positive, got {config.distillation_config.temperature}")
        
        # Validate training parameters
        if config.training_config.epochs <= 0:
            issues.append(f"Training epochs must be positive, got {config.training_config.epochs}")
        
        if config.training_config.batch_size <= 0:
            issues.append(f"Batch size must be positive, got {config.training_config.batch_size}")
        
        if config.training_config.learning_rate <= 0:
            issues.append(f"Learning rate must be positive, got {config.training_config.learning_rate}")
        
        # Validate model architecture
        if not config.model_config.hidden_sizes:
            issues.append("Model must have at least one hidden layer")
        
        for i, size in enumerate(config.model_config.hidden_sizes):
            if size <= 0:
                issues.append(f"Hidden layer {i} size must be positive, got {size}")
        
        return issues
    
    def _dict_to_config(self, config_dict: Dict[str, Any]) -> ExperimentConfig:
        """Convert dictionary to ExperimentConfig."""
        # Handle nested configurations
        if 'model_config' in config_dict:
            config_dict['model_config'] = ModelConfig(**config_dict['model_config'])
        
        if 'training_config' in config_dict:
            config_dict['training_config'] = TrainingConfig(**config_dict['training_config'])
        
        if 'pruning_config' in config_dict:
            pruning_dict = config_dict['pruning_config']
            if 'method' in pruning_dict:
                pruning_dict['method'] = PruningMethod(pruning_dict['method'])
            config_dict['pruning_config'] = PruningConfig(**pruning_dict)
        
        if 'quantization_config' in config_dict:
            quant_dict = config_dict['quantization_config']
            if 'method' in quant_dict:
                quant_dict['method'] = QuantizationMethod(quant_dict['method'])
            config_dict['quantization_config'] = QuantizationConfig(**quant_dict)
        
        if 'distillation_config' in config_dict:
            config_dict['distillation_config'] = DistillationConfig(**config_dict['distillation_config'])
        
        if 'strategy' in config_dict:
            config_dict['strategy'] = CompressionStrategy(config_dict['strategy'])
        
        return ExperimentConfig(**config_dict)
    
    def get_config_summary(self, config: ExperimentConfig) -> str:
        """Get a summary of the configuration."""
        summary = f"""
Configuration Summary: {config.name}
Description: {config.description}
Strategy: {config.strategy.value}

Model Architecture:
  - Input Size: {config.model_config.input_size}
  - Hidden Sizes: {config.model_config.hidden_sizes}
  - Output Classes: {config.model_config.num_classes}
  - Dropout: {config.model_config.dropout}

Training:
  - Epochs: {config.training_config.epochs}
  - Batch Size: {config.training_config.batch_size}
  - Learning Rate: {config.training_config.learning_rate}
  - Optimizer: {config.training_config.optimizer}

Compression Techniques:
  - Pruning: {config.pruning_config.method.value} ({config.pruning_config.ratio*100:.1f}%)
  - Quantization: {config.quantization_config.method.value}
  - Distillation: Temperature {config.distillation_config.temperature}, Alpha {config.distillation_config.alpha}
        """
        return summary.strip()

# Utility functions
def create_config_from_args(args: Dict[str, Any]) -> ExperimentConfig:
    """Create configuration from command line arguments."""
    config = ExperimentConfig()
    
    # Update config based on provided arguments
    for key, value in args.items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif hasattr(config.training_config, key):
            setattr(config.training_config, key, value)
        elif hasattr(config.model_config, key):
            setattr(config.model_config, key, value)
        elif hasattr(config.pruning_config, key):
            setattr(config.pruning_config, key, value)
        elif hasattr(config.quantization_config, key):
            setattr(config.quantization_config, key, value)
        elif hasattr(config.distillation_config, key):
            setattr(config.distillation_config, key, value)
    
    return config

def merge_configs(base_config: ExperimentConfig, override_config: ExperimentConfig) -> ExperimentConfig:
    """Merge two configurations, with override taking precedence."""
    base_dict = asdict(base_config)
    override_dict = asdict(override_config)
    
    # Recursively merge dictionaries
    def merge_dicts(base: Dict, override: Dict) -> Dict:
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                base[key] = merge_dicts(base[key], value)
            else:
                base[key] = value
        return base
    
    merged_dict = merge_dicts(base_dict, override_dict)
    return ExperimentConfig(**merged_dict)

if __name__ == "__main__":
    # Example usage
    config_manager = ConfigManager()
    
    # Create default config
    config = config_manager.create_default_config()
    print("Default Configuration:")
    print(config_manager.get_config_summary(config))
    
    # Create preset config
    preset_config = config_manager.create_preset_config("mobile_optimized")
    print("\nMobile Optimized Configuration:")
    print(config_manager.get_config_summary(preset_config))
    
    # Validate config
    issues = config_manager.validate_config(preset_config)
    if issues:
        print(f"\nValidation Issues: {issues}")
    else:
        print("\nConfiguration is valid!")
    
    # Save config
    config_manager.save_config(preset_config, "mobile_config.yaml")
    print("\nConfiguration saved to mobile_config.yaml")
