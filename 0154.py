# Project 154: Advanced Model Compression Techniques
# Description:
# This project demonstrates modern model compression techniques including pruning, quantization, 
# and knowledge distillation using PyTorch. It includes a web UI for visualization and a mock 
# database for storing results.

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.quantization
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import logging
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
import time
from datetime import datetime
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('compression.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class CompressionConfig:
    """Configuration for model compression experiments."""
    pruning_ratio: float = 0.5
    quantization_type: str = "dynamic"  # dynamic, static, qat
    distillation_temperature: float = 3.0
    distillation_alpha: float = 0.7
    batch_size: int = 64
    learning_rate: float = 0.001
    epochs: int = 5
    device: str = "auto"

@dataclass
class ModelMetrics:
    """Store model performance metrics."""
    accuracy: float
    model_size_mb: float
    inference_time_ms: float
    compression_ratio: float
    technique: str
    timestamp: str

class MockDatabase:
    """Mock database for storing model metrics and results."""
    
    def __init__(self, db_path: str = "model_metrics.json"):
        self.db_path = Path(db_path)
        self.data: List[Dict] = []
        self.load_data()
    
    def load_data(self) -> None:
        """Load existing data from file."""
        if self.db_path.exists():
            try:
                with open(self.db_path, 'r') as f:
                    self.data = json.load(f)
                logger.info(f"Loaded {len(self.data)} records from database")
            except Exception as e:
                logger.error(f"Error loading database: {e}")
                self.data = []
        else:
            self.data = []
    
    def save_data(self) -> None:
        """Save data to file."""
        try:
            with open(self.db_path, 'w') as f:
                json.dump(self.data, f, indent=2)
            logger.info(f"Saved {len(self.data)} records to database")
        except Exception as e:
            logger.error(f"Error saving database: {e}")
    
    def insert_metrics(self, metrics: ModelMetrics) -> None:
        """Insert new metrics into database."""
        self.data.append(asdict(metrics))
        self.save_data()
    
    def get_all_metrics(self) -> List[Dict]:
        """Get all metrics from database."""
        return self.data.copy()
    
    def get_metrics_by_technique(self, technique: str) -> List[Dict]:
        """Get metrics filtered by compression technique."""
        return [m for m in self.data if m['technique'] == technique]

class AdvancedNN(nn.Module):
    """Advanced neural network with better architecture for compression experiments."""
    
    def __init__(self, input_size: int = 784, hidden_sizes: List[int] = [256, 128], 
                 num_classes: int = 10, dropout: float = 0.2):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
        self.input_size = input_size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = x.view(x.size(0), -1)
        return self.network(x)
    
    def get_model_size(self) -> float:
        """Calculate model size in MB."""
        param_size = 0
        buffer_size = 0
        
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        return (param_size + buffer_size) / (1024 * 1024)  # Convert to MB

class CompressionEngine:
    """Main engine for applying various compression techniques."""
    
    def __init__(self, config: CompressionConfig):
        self.config = config
        self.device = self._setup_device()
        self.db = MockDatabase()
        logger.info(f"CompressionEngine initialized with device: {self.device}")
    
    def _setup_device(self) -> torch.device:
        """Setup computation device."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
                logger.info("Using CUDA device")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
                logger.info("Using MPS device")
            else:
                device = torch.device("cpu")
                logger.info("Using CPU device")
        else:
            device = torch.device(self.config.device)
        
        return device
    
    def load_data(self) -> Tuple[DataLoader, DataLoader]:
        """Load and prepare MNIST dataset."""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_set = torchvision.datasets.MNIST(
            './data', train=True, download=True, transform=transform
        )
        test_set = torchvision.datasets.MNIST(
            './data', train=False, download=True, transform=transform
        )
        
        train_loader = DataLoader(
            train_set, batch_size=self.config.batch_size, shuffle=True, num_workers=2
        )
        test_loader = DataLoader(
            test_set, batch_size=1000, shuffle=False, num_workers=2
        )
        
        logger.info(f"Loaded MNIST dataset: {len(train_set)} train, {len(test_set)} test samples")
        return train_loader, test_loader
    
    def train_model(self, model: nn.Module, train_loader: DataLoader, 
                   epochs: Optional[int] = None) -> nn.Module:
        """Train the model with proper error handling."""
        epochs = epochs or self.config.epochs
        model = model.to(self.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        criterion = nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.7)
        
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    logger.info(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}')
            
            scheduler.step()
            avg_loss = total_loss / len(train_loader)
            logger.info(f'Epoch {epoch} completed. Average Loss: {avg_loss:.4f}')
        
        return model
    
    def evaluate_model(self, model: nn.Module, test_loader: DataLoader) -> Tuple[float, float]:
        """Evaluate model accuracy and inference time."""
        model.eval()
        correct = 0
        total = 0
        inference_times = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Measure inference time
                start_time = time.time()
                output = model(data)
                inference_time = (time.time() - start_time) * 1000  # Convert to ms
                inference_times.append(inference_time)
                
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        accuracy = correct / total
        avg_inference_time = np.mean(inference_times)
        
        return accuracy, avg_inference_time
    
    def apply_pruning(self, model: nn.Module, pruning_ratio: Optional[float] = None) -> nn.Module:
        """Apply structured and unstructured pruning."""
        pruning_ratio = pruning_ratio or self.config.pruning_ratio
        
        # Apply L1 unstructured pruning to linear layers
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                prune.l1_unstructured(module, name='weight', amount=pruning_ratio)
        
        logger.info(f"Applied {pruning_ratio*100:.1f}% pruning to linear layers")
        return model
    
    def apply_quantization(self, model: nn.Module, quant_type: Optional[str] = None) -> nn.Module:
        """Apply quantization based on specified type."""
        quant_type = quant_type or self.config.quantization_type
        
        if quant_type == "dynamic":
            quantized_model = torch.quantization.quantize_dynamic(
                model, {nn.Linear}, dtype=torch.qint8
            )
        elif quant_type == "static":
            # Prepare model for static quantization
            model.eval()
            model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            torch.quantization.prepare(model, inplace=True)
            
            # Calibrate with sample data
            sample_data = torch.randn(1, 784).to(self.device)
            model(sample_data)
            
            quantized_model = torch.quantization.convert(model, inplace=False)
        else:
            raise ValueError(f"Unsupported quantization type: {quant_type}")
        
        logger.info(f"Applied {quant_type} quantization")
        return quantized_model
    
    def apply_knowledge_distillation(self, teacher_model: nn.Module, 
                                   train_loader: DataLoader) -> nn.Module:
        """Apply knowledge distillation to create a smaller student model."""
        # Create smaller student model
        student_model = AdvancedNN(hidden_sizes=[128, 64])
        student_model = student_model.to(self.device)
        
        optimizer = torch.optim.Adam(student_model.parameters(), lr=self.config.learning_rate)
        
        # Distillation loss
        def distillation_loss(student_outputs, teacher_outputs, labels, alpha, temperature):
            soft_loss = nn.KLDivLoss(reduction='batchmean')(
                nn.functional.log_softmax(student_outputs / temperature, dim=1),
                nn.functional.softmax(teacher_outputs / temperature, dim=1)
            )
            hard_loss = nn.CrossEntropyLoss()(student_outputs, labels)
            return alpha * soft_loss + (1 - alpha) * hard_loss
        
        teacher_model.eval()
        student_model.train()
        
        for epoch in range(self.config.epochs):
            for data, target in train_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                with torch.no_grad():
                    teacher_outputs = teacher_model(data)
                
                student_outputs = student_model(data)
                loss = distillation_loss(
                    student_outputs, teacher_outputs, target,
                    self.config.distillation_alpha, self.config.distillation_temperature
                )
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        logger.info("Applied knowledge distillation")
        return student_model
    
    def run_compression_experiment(self) -> Dict[str, Any]:
        """Run complete compression experiment."""
        logger.info("Starting compression experiment")
        
        # Load data
        train_loader, test_loader = self.load_data()
        
        # Train original model
        logger.info("Training original model...")
        original_model = AdvancedNN()
        original_model = self.train_model(original_model, train_loader)
        
        # Evaluate original model
        orig_accuracy, orig_inference_time = self.evaluate_model(original_model, test_loader)
        orig_size = original_model.get_model_size()
        
        logger.info(f"Original model - Accuracy: {orig_accuracy:.4f}, Size: {orig_size:.2f}MB")
        
        # Store original metrics
        orig_metrics = ModelMetrics(
            accuracy=orig_accuracy,
            model_size_mb=orig_size,
            inference_time_ms=orig_inference_time,
            compression_ratio=1.0,
            technique="original",
            timestamp=datetime.now().isoformat()
        )
        self.db.insert_metrics(orig_metrics)
        
        results = {
            "original": {
                "model": original_model,
                "metrics": orig_metrics
            }
        }
        
        # Apply pruning
        logger.info("Applying pruning...")
        pruned_model = self.apply_pruning(original_model)
        pruned_accuracy, pruned_inference_time = self.evaluate_model(pruned_model, test_loader)
        pruned_size = pruned_model.get_model_size()
        
        pruned_metrics = ModelMetrics(
            accuracy=pruned_accuracy,
            model_size_mb=pruned_size,
            inference_time_ms=pruned_inference_time,
            compression_ratio=orig_size / pruned_size,
            technique="pruning",
            timestamp=datetime.now().isoformat()
        )
        self.db.insert_metrics(pruned_metrics)
        results["pruned"] = {"model": pruned_model, "metrics": pruned_metrics}
        
        # Apply quantization
        logger.info("Applying quantization...")
        quantized_model = self.apply_quantization(pruned_model)
        quant_accuracy, quant_inference_time = self.evaluate_model(quantized_model, test_loader)
        quant_size = quantized_model.get_model_size()
        
        quant_metrics = ModelMetrics(
            accuracy=quant_accuracy,
            model_size_mb=quant_size,
            inference_time_ms=quant_inference_time,
            compression_ratio=orig_size / quant_size,
            technique="quantization",
            timestamp=datetime.now().isoformat()
        )
        self.db.insert_metrics(quant_metrics)
        results["quantized"] = {"model": quantized_model, "metrics": quant_metrics}
        
        # Apply knowledge distillation
        logger.info("Applying knowledge distillation...")
        distilled_model = self.apply_knowledge_distillation(original_model, train_loader)
        dist_accuracy, dist_inference_time = self.evaluate_model(distilled_model, test_loader)
        dist_size = distilled_model.get_model_size()
        
        dist_metrics = ModelMetrics(
            accuracy=dist_accuracy,
            model_size_mb=dist_size,
            inference_time_ms=dist_inference_time,
            compression_ratio=orig_size / dist_size,
            technique="distillation",
            timestamp=datetime.now().isoformat()
        )
        self.db.insert_metrics(dist_metrics)
        results["distilled"] = {"model": distilled_model, "metrics": dist_metrics}
        
        logger.info("Compression experiment completed")
        return results

def main():
    """Main function to run the compression experiment."""
    # Configuration
    config = CompressionConfig(
        pruning_ratio=0.5,
        quantization_type="dynamic",
        distillation_temperature=3.0,
        distillation_alpha=0.7,
        batch_size=64,
        learning_rate=0.001,
        epochs=3,
        device="auto"
    )
    
    # Initialize compression engine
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

if __name__ == "__main__":
    main()