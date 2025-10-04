"""
Comprehensive test suite for Model Compression Techniques
Tests all compression methods, database operations, and UI components.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
import json
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys

# Add the project directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from 0154 import (
    CompressionConfig, ModelMetrics, MockDatabase, AdvancedNN, 
    CompressionEngine
)

class TestCompressionConfig:
    """Test CompressionConfig dataclass."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = CompressionConfig()
        assert config.pruning_ratio == 0.5
        assert config.quantization_type == "dynamic"
        assert config.distillation_temperature == 3.0
        assert config.distillation_alpha == 0.7
        assert config.batch_size == 64
        assert config.learning_rate == 0.001
        assert config.epochs == 5
        assert config.device == "auto"
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = CompressionConfig(
            pruning_ratio=0.3,
            quantization_type="static",
            batch_size=32,
            epochs=10
        )
        assert config.pruning_ratio == 0.3
        assert config.quantization_type == "static"
        assert config.batch_size == 32
        assert config.epochs == 10

class TestModelMetrics:
    """Test ModelMetrics dataclass."""
    
    def test_metrics_creation(self):
        """Test metrics creation and serialization."""
        metrics = ModelMetrics(
            accuracy=0.95,
            model_size_mb=2.5,
            inference_time_ms=10.5,
            compression_ratio=2.0,
            technique="pruning",
            timestamp="2024-01-01T00:00:00"
        )
        
        assert metrics.accuracy == 0.95
        assert metrics.model_size_mb == 2.5
        assert metrics.inference_time_ms == 10.5
        assert metrics.compression_ratio == 2.0
        assert metrics.technique == "pruning"
        assert metrics.timestamp == "2024-01-01T00:00:00"

class TestMockDatabase:
    """Test MockDatabase functionality."""
    
    def test_database_creation(self):
        """Test database creation and initialization."""
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
            db = MockDatabase(tmp.name)
            assert db.db_path == Path(tmp.name)
            assert db.data == []
            os.unlink(tmp.name)
    
    def test_insert_and_retrieve_metrics(self):
        """Test inserting and retrieving metrics."""
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
            db = MockDatabase(tmp.name)
            
            metrics = ModelMetrics(
                accuracy=0.95,
                model_size_mb=2.5,
                inference_time_ms=10.5,
                compression_ratio=2.0,
                technique="pruning",
                timestamp="2024-01-01T00:00:00"
            )
            
            db.insert_metrics(metrics)
            assert len(db.data) == 1
            assert db.data[0]['accuracy'] == 0.95
            
            # Test retrieval
            all_metrics = db.get_all_metrics()
            assert len(all_metrics) == 1
            
            pruning_metrics = db.get_metrics_by_technique("pruning")
            assert len(pruning_metrics) == 1
            
            other_metrics = db.get_metrics_by_technique("quantization")
            assert len(other_metrics) == 0
            
            os.unlink(tmp.name)
    
    def test_database_persistence(self):
        """Test database persistence across instances."""
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
            # First instance
            db1 = MockDatabase(tmp.name)
            metrics = ModelMetrics(
                accuracy=0.95,
                model_size_mb=2.5,
                inference_time_ms=10.5,
                compression_ratio=2.0,
                technique="pruning",
                timestamp="2024-01-01T00:00:00"
            )
            db1.insert_metrics(metrics)
            
            # Second instance should load existing data
            db2 = MockDatabase(tmp.name)
            assert len(db2.data) == 1
            assert db2.data[0]['accuracy'] == 0.95
            
            os.unlink(tmp.name)

class TestAdvancedNN:
    """Test AdvancedNN model."""
    
    def test_model_creation(self):
        """Test model creation with default parameters."""
        model = AdvancedNN()
        assert isinstance(model, nn.Module)
        assert model.input_size == 784
    
    def test_model_forward(self):
        """Test model forward pass."""
        model = AdvancedNN()
        x = torch.randn(2, 28, 28)  # Batch of 2 MNIST images
        output = model(x)
        assert output.shape == (2, 10)  # Batch size 2, 10 classes
    
    def test_model_size_calculation(self):
        """Test model size calculation."""
        model = AdvancedNN()
        size = model.get_model_size()
        assert isinstance(size, float)
        assert size > 0
    
    def test_custom_architecture(self):
        """Test model with custom architecture."""
        model = AdvancedNN(hidden_sizes=[128, 64], dropout=0.3)
        x = torch.randn(1, 28, 28)
        output = model(x)
        assert output.shape == (1, 10)

class TestCompressionEngine:
    """Test CompressionEngine functionality."""
    
    @pytest.fixture
    def engine(self):
        """Create a compression engine for testing."""
        config = CompressionConfig(epochs=1, batch_size=32)
        return CompressionEngine(config)
    
    def test_engine_initialization(self, engine):
        """Test engine initialization."""
        assert isinstance(engine.config, CompressionConfig)
        assert isinstance(engine.device, torch.device)
        assert isinstance(engine.db, MockDatabase)
    
    def test_device_setup(self):
        """Test device setup logic."""
        config = CompressionConfig(device="cpu")
        engine = CompressionEngine(config)
        assert engine.device.type == "cpu"
    
    @patch('torchvision.datasets.MNIST')
    def test_data_loading(self, mock_mnist, engine):
        """Test data loading functionality."""
        # Mock MNIST dataset
        mock_train = MagicMock()
        mock_test = MagicMock()
        mock_train.__len__ = MagicMock(return_value=1000)
        mock_test.__len__ = MagicMock(return_value=200)
        
        mock_mnist.side_effect = [mock_train, mock_test]
        
        train_loader, test_loader = engine.load_data()
        assert train_loader is not None
        assert test_loader is not None
    
    def test_model_training(self, engine):
        """Test model training functionality."""
        model = AdvancedNN()
        
        # Create mock data loader
        mock_data = [(torch.randn(32, 28, 28), torch.randint(0, 10, (32,))) for _ in range(10)]
        mock_loader = MagicMock()
        mock_loader.__iter__ = MagicMock(return_value=iter(mock_data))
        mock_loader.__len__ = MagicMock(return_value=10)
        
        trained_model = engine.train_model(model, mock_loader, epochs=1)
        assert isinstance(trained_model, nn.Module)
    
    def test_model_evaluation(self, engine):
        """Test model evaluation functionality."""
        model = AdvancedNN()
        
        # Create mock data loader
        mock_data = [(torch.randn(32, 28, 28), torch.randint(0, 10, (32,))) for _ in range(5)]
        mock_loader = MagicMock()
        mock_loader.__iter__ = MagicMock(return_value=iter(mock_data))
        mock_loader.__len__ = MagicMock(return_value=5)
        mock_loader.dataset = MagicMock()
        mock_loader.dataset.__len__ = MagicMock(return_value=160)  # 5 batches * 32 samples
        
        accuracy, inference_time = engine.evaluate_model(model, mock_loader)
        assert isinstance(accuracy, float)
        assert isinstance(inference_time, float)
        assert 0 <= accuracy <= 1
        assert inference_time >= 0
    
    def test_pruning_application(self, engine):
        """Test pruning application."""
        model = AdvancedNN()
        original_params = sum(p.numel() for p in model.parameters())
        
        pruned_model = engine.apply_pruning(model, pruning_ratio=0.3)
        
        # Check that pruning was applied
        pruned_params = sum(p.numel() for p in pruned_model.parameters())
        assert pruned_params <= original_params
    
    def test_quantization_application(self, engine):
        """Test quantization application."""
        model = AdvancedNN()
        model.eval()
        
        quantized_model = engine.apply_quantization(model, quant_type="dynamic")
        assert isinstance(quantized_model, nn.Module)
    
    def test_knowledge_distillation(self, engine):
        """Test knowledge distillation."""
        teacher_model = AdvancedNN()
        
        # Create mock data loader
        mock_data = [(torch.randn(32, 28, 28), torch.randint(0, 10, (32,))) for _ in range(5)]
        mock_loader = MagicMock()
        mock_loader.__iter__ = MagicMock(return_value=iter(mock_data))
        mock_loader.__len__ = MagicMock(return_value=5)
        
        student_model = engine.apply_knowledge_distillation(teacher_model, mock_loader)
        assert isinstance(student_model, nn.Module)
        assert student_model != teacher_model

class TestIntegration:
    """Integration tests for the complete compression pipeline."""
    
    @patch('torchvision.datasets.MNIST')
    def test_full_compression_experiment(self, mock_mnist):
        """Test the complete compression experiment."""
        # Mock MNIST dataset
        mock_train = MagicMock()
        mock_test = MagicMock()
        mock_train.__len__ = MagicMock(return_value=1000)
        mock_test.__len__ = MagicMock(return_value=200)
        
        mock_mnist.side_effect = [mock_train, mock_test]
        
        config = CompressionConfig(epochs=1, batch_size=32)
        engine = CompressionEngine(config)
        
        # Mock data loaders
        mock_train_data = [(torch.randn(32, 28, 28), torch.randint(0, 10, (32,))) for _ in range(10)]
        mock_test_data = [(torch.randn(32, 28, 28), torch.randint(0, 10, (32,))) for _ in range(5)]
        
        mock_train_loader = MagicMock()
        mock_train_loader.__iter__ = MagicMock(return_value=iter(mock_train_data))
        mock_train_loader.__len__ = MagicMock(return_value=10)
        
        mock_test_loader = MagicMock()
        mock_test_loader.__iter__ = MagicMock(return_value=iter(mock_test_data))
        mock_test_loader.__len__ = MagicMock(return_value=5)
        mock_test_loader.dataset = MagicMock()
        mock_test_loader.dataset.__len__ = MagicMock(return_value=160)
        
        with patch.object(engine, 'load_data', return_value=(mock_train_loader, mock_test_loader)):
            results = engine.run_compression_experiment()
        
        # Check that all compression techniques were applied
        expected_techniques = ['original', 'pruned', 'quantized', 'distilled']
        assert all(technique in results for technique in expected_techniques)
        
        # Check that metrics were stored in database
        db_metrics = engine.db.get_all_metrics()
        assert len(db_metrics) == 4  # One for each technique

class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_invalid_quantization_type(self):
        """Test handling of invalid quantization type."""
        config = CompressionConfig(quantization_type="invalid")
        engine = CompressionEngine(config)
        
        model = AdvancedNN()
        with pytest.raises(ValueError):
            engine.apply_quantization(model, quant_type="invalid")
    
    def test_empty_database_operations(self):
        """Test operations on empty database."""
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
            db = MockDatabase(tmp.name)
            
            # Test retrieval from empty database
            assert db.get_all_metrics() == []
            assert db.get_metrics_by_technique("pruning") == []
            
            os.unlink(tmp.name)
    
    def test_model_size_calculation_edge_cases(self):
        """Test model size calculation with edge cases."""
        model = AdvancedNN()
        
        # Test with no parameters (should not happen in practice)
        original_parameters = list(model.parameters())
        for param in original_parameters:
            param.data = torch.empty(0)
        
        size = model.get_model_size()
        assert isinstance(size, float)
        assert size >= 0

# Performance tests
class TestPerformance:
    """Performance and benchmarking tests."""
    
    def test_model_inference_speed(self):
        """Test model inference speed."""
        model = AdvancedNN()
        model.eval()
        
        # Warm up
        x = torch.randn(1, 28, 28)
        for _ in range(10):
            _ = model(x)
        
        # Measure inference time
        import time
        start_time = time.time()
        for _ in range(100):
            _ = model(x)
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 100
        assert avg_time < 0.01  # Should be fast for MNIST
    
    def test_compression_ratio_calculation(self):
        """Test compression ratio calculation accuracy."""
        original_size = 10.0  # MB
        compressed_size = 5.0  # MB
        expected_ratio = 2.0
        
        metrics = ModelMetrics(
            accuracy=0.95,
            model_size_mb=compressed_size,
            inference_time_ms=10.0,
            compression_ratio=original_size / compressed_size,
            technique="pruning",
            timestamp="2024-01-01T00:00:00"
        )
        
        assert metrics.compression_ratio == expected_ratio

# Utility functions for testing
def create_mock_model():
    """Create a mock model for testing."""
    return AdvancedNN(hidden_sizes=[64, 32])

def create_mock_data_loader(batch_size=32, num_batches=10):
    """Create a mock data loader for testing."""
    mock_data = [(torch.randn(batch_size, 28, 28), torch.randint(0, 10, (batch_size,))) 
                 for _ in range(num_batches)]
    mock_loader = MagicMock()
    mock_loader.__iter__ = MagicMock(return_value=iter(mock_data))
    mock_loader.__len__ = MagicMock(return_value=num_batches)
    return mock_loader

if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
