"""
Configuration Management Module
Handles configuration loading and default settings.
"""

import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """Configuration manager for the project."""
    
    DEFAULT_CONFIG = {
        'model': {
            'input_shape': [224, 224, 3],
            'num_classes': 3,
            'model_type': 'custom',  # 'custom' or 'transfer'
            'base_model': 'mobilenet',  # 'mobilenet' or 'resnet'
            'learning_rate': 0.001,
            'optimizer': 'adam'
        },
        'training': {
            'epochs': 50,
            'batch_size': 32,
            'validation_split': 0.2,
            'early_stopping_patience': 10,
            'reduce_lr_patience': 5,
            'reduce_lr_factor': 0.5,
            'min_learning_rate': 1e-7
        },
        'data': {
            'target_size': [224, 224],
            'augmentation': {
                'rotation_range': 20,
                'width_shift_range': 0.2,
                'height_shift_range': 0.2,
                'horizontal_flip': True,
                'zoom_range': 0.2,
                'brightness_range': [0.8, 1.2]
            },
            'image_extensions': ['.jpg', '.jpeg', '.png', '.bmp']
        },
        'paths': {
            'data_dir': 'data',
            'models_dir': 'models',
            'reports_dir': 'reports',
            'logs_dir': 'logs'
        },
        'classification': {
            'confidence_threshold': 0.7,
            'batch_size': 32
        },
        'reporting': {
            'include_probabilities': True,
            'generate_visualization': True,
            'low_confidence_threshold': 0.7
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML or JSON config file (optional)
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        if config_path and os.path.exists(config_path):
            self.load_from_file(config_path)
        
        # Create directories
        self._create_directories()
    
    def load_from_file(self, config_path: str):
        """Load configuration from YAML or JSON file."""
        config_path = Path(config_path)
        
        if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
            with open(config_path, 'r') as f:
                file_config = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            with open(config_path, 'r') as f:
                file_config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        # Deep merge with defaults
        self.config = self._deep_merge(self.config, file_config)
    
    def _deep_merge(self, base: Dict, update: Dict) -> Dict:
        """Deep merge two dictionaries."""
        result = base.copy()
        for key, value in update.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    def _create_directories(self):
        """Create necessary directories if they don't exist."""
        for dir_key in ['data_dir', 'models_dir', 'reports_dir', 'logs_dir']:
            dir_path = self.get('paths', dir_key)
            os.makedirs(dir_path, exist_ok=True)
    
    def get(self, *keys, default=None):
        """
        Get configuration value using dot notation.
        
        Args:
            *keys: Keys to traverse (e.g., 'model', 'learning_rate')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key, default)
            else:
                return default
        return value if value is not None else default
    
    def set(self, *keys, value):
        """
        Set configuration value using dot notation.
        
        Args:
            *keys: Keys to traverse
            value: Value to set
        """
        config = self.config
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        config[keys[-1]] = value
    
    def save_to_file(self, config_path: str, format: str = 'yaml'):
        """
        Save current configuration to file.
        
        Args:
            config_path: Path to save config file
            format: 'yaml' or 'json'
        """
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == 'yaml':
            with open(config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
        elif format.lower() == 'json':
            with open(config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def to_dict(self) -> Dict:
        """Return configuration as dictionary."""
        return self.config.copy()


# Global config instance
_global_config: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """
    Get or create global configuration instance.
    
    Args:
        config_path: Optional path to config file
        
    Returns:
        Config instance
    """
    global _global_config
    if _global_config is None:
        _global_config = Config(config_path)
    return _global_config


def reset_config():
    """Reset global configuration (useful for testing)."""
    global _global_config
    _global_config = None



