#!/usr/bin/env python3
"""
Email Classifier Training Script

This script trains a BERT-based model for binary email classification.
The model classifies emails as either 'job application' (1) or 'negative samples' (0).

Usage:
    python train.py --data_path ../../data/labeled_emails.csv --output_dir ./models/email_classifier
"""

import argparse
import os
import sys
import json
from pathlib import Path

# Add the current directory to the path so we can import our modules
sys.path.append(str(Path(__file__).parent))

from data_loader import EmailDataLoader
from finetune import EmailClassifierTrainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train email classifier')
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/finetune.json',
        help='Path to configuration JSON file (default: config/finetune.json)'
    )
    
    return parser.parse_args()

def load_config(config_path):
    """Load configuration from JSON file."""
    if not os.path.exists(config_path):
        print(f"Error: Configuration file not found at {config_path}")
        sys.exit(1)
    
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"Configuration loaded from: {config_path}")
        return config
    except Exception as e:
        print(f"Error loading configuration file: {e}")
        sys.exit(1)

def main():
    """Main training function."""
    args = parse_args()
    
    # Load configuration from file
    config = load_config(args.config)
    
    # Check for required fields
    required_fields = ['csv_path', 'output_dir', 'model_name', 'max_length', 'batch_size', 'learning_rate', 'num_epochs', 'test_size', 'random_state']
    missing_fields = [field for field in required_fields if field not in config]
    
    if missing_fields:
        print(f"Error: Missing required fields in configuration file: {missing_fields}")
        sys.exit(1)
    
    if not os.path.exists(config['csv_path']):
        print(f"Error: Data file not found at {config['csv_path']}")
        sys.exit(1)
    
    print("=" * 50)
    print("Email Classifier Training")
    print("=" * 50)
    print(f"Configuration file: {args.config}")
    print(f"Data path: {config['csv_path']}")
    print(f"Output directory: {config['output_dir']}")
    print(f"Model: {config['model_name']}")
    print(f"Max length: {config['max_length']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Learning rate: {config['learning_rate']}")
    print(f"Number of epochs: {config['num_epochs']}")
    print(f"Test size: {config['test_size']}")
    print(f"Random state: {config['random_state']}")
    print("=" * 50)
    
    try:
        print("Loading data...")
        data_loader = EmailDataLoader(
            csv_path=config['csv_path'],
            model_name=config['model_name'],
            max_length=config['max_length'],
            batch_size=config['batch_size'],
            test_size=config['test_size'],
            random_state=config['random_state']
        )
        
        train_loader, val_loader = data_loader.get_data_loaders()
        
        print("Calculating class weights...")
        class_weights = data_loader.get_class_weights()
        print(f"Class weights: {class_weights.tolist()}")
        
        print("Initializing trainer...")
        trainer = EmailClassifierTrainer(
            model_name=config['model_name'],
            output_dir=config['output_dir'],
            max_length=config['max_length'],
            batch_size=config['batch_size'],
            learning_rate=config['learning_rate'],
            num_epochs=config['num_epochs']
        )
        
        print("Starting training...")
        model, tokenizer, history = trainer.train(train_loader, val_loader, class_weights)
        
        print("\n" + "=" * 50)
        print("Training completed successfully!")
        print(f"Model saved to: {config['output_dir']}")
        print("=" * 50)
        
        if history:
            best_epoch = max(history, key=lambda x: x['val_f1'])
            print(f"Best model achieved F1 score: {best_epoch['val_f1']:.4f} on epoch {best_epoch['epoch']}")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main() 