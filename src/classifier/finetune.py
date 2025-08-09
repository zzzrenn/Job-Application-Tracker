import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import numpy as np
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging
from datetime import datetime

from data_loader import EmailDataLoader


class EmailClassifierTrainer:
    """
    Trainer class for fine-tuning email classification models.
    """
    
    def __init__(self, 
                 model_name='bert-base-uncased',
                 device=None,
                 output_dir='./models',
                 max_length=512,
                 batch_size=16,
                 learning_rate=2e-5,
                 num_epochs=3,
                 warmup_steps=0,
                 weight_decay=0.01):
        
        self.model_name = model_name
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = output_dir
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        self.logger.info(f"Using device: {self.device}")
        self.logger.info(f"Model: {model_name}")
        
    def _setup_logging(self):
        """Setup logging configuration."""
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
        # Create handlers
        c_handler = logging.StreamHandler()
        f_handler = logging.FileHandler(os.path.join(self.output_dir, 'training.log'))
        
        # Create formatters and add it to handlers
        log_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        c_handler.setFormatter(log_format)
        f_handler.setFormatter(log_format)
        
        # Add handlers to the logger
        self.logger.addHandler(c_handler)
        self.logger.addHandler(f_handler)
        
    def _compute_metrics(self, preds, labels):
        """Compute evaluation metrics."""
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
        acc = accuracy_score(labels, preds)
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    def _evaluate(self, model, data_loader):
        """Evaluate the model on validation data."""
        model.eval()
        total_loss = 0
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                
                total_loss += loss.item()
                
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(data_loader)
        metrics = self._compute_metrics(predictions, true_labels)
        
        return avg_loss, metrics
    
    def _plot_training_curves(self, training_history):
        """Plot training curves for loss and metrics."""
        epochs = [h['epoch'] for h in training_history]
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Curves', fontsize=16)
        
        # Loss plot
        ax1.plot(epochs, [h['train_loss'] for h in training_history], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, [h['val_loss'] for h in training_history], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax2.plot(epochs, [h['train_accuracy'] for h in training_history], 'b-', label='Train Accuracy', linewidth=2)
        ax2.plot(epochs, [h['val_accuracy'] for h in training_history], 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # F1 Score plot
        ax3.plot(epochs, [h['train_f1'] for h in training_history], 'b-', label='Train F1', linewidth=2)
        ax3.plot(epochs, [h['val_f1'] for h in training_history], 'r-', label='Validation F1', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('F1 Score')
        ax3.set_title('Training and Validation F1 Score')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Combined metrics plot
        ax4.plot(epochs, [h['train_accuracy'] for h in training_history], 'b-', label='Train Accuracy', linewidth=2)
        ax4.plot(epochs, [h['val_accuracy'] for h in training_history], 'r-', label='Validation Accuracy', linewidth=2)
        ax4.plot(epochs, [h['train_f1'] for h in training_history], 'b--', label='Train F1', linewidth=2)
        ax4.plot(epochs, [h['val_f1'] for h in training_history], 'r--', label='Validation F1', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Score')
        ax4.set_title('Combined Metrics')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the plot
        plot_path = os.path.join(self.output_dir, 'training_curves.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"Training curves saved to: {plot_path}")
        
        
    def train(self, train_loader, val_loader, class_weights=None):
        """Train the model."""
        # Load model and tokenizer
        self.logger.info("Loading model and tokenizer...")
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2,
            problem_type="single_label_classification"
        )
        
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Move model to device
        model.to(self.device)
        
        # Setup optimizer and scheduler
        optimizer = AdamW(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        
        total_steps = len(train_loader) * self.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_steps
        )
        
        # Setup loss function with class weights if provided
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
        
        # Training loop
        best_f1 = 0
        training_history = []
        
        self.logger.info("Starting training...")
        
        for epoch in range(self.num_epochs):
            self.logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")
            
            # Training phase
            model.train()
            total_train_loss = 0
            train_preds = []
            train_labels = []
            
            train_progress = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
            
            for batch in train_progress:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                model.zero_grad()
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                
                optimizer.step()
                scheduler.step()
                
                total_train_loss += loss.item()
                
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                
                train_preds.extend(preds.cpu().numpy())
                train_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                train_progress.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Calculate training metrics
            avg_train_loss = total_train_loss / len(train_loader)
            train_metrics = self._compute_metrics(train_preds, train_labels)
            
            # Validation phase
            avg_val_loss, val_metrics = self._evaluate(model, val_loader)
            
            # Log results
            self.logger.info(f"Epoch {epoch + 1} Results:")
            self.logger.info(f"  Training Loss: {avg_train_loss:.4f}")
            self.logger.info(f"  Training Accuracy: {train_metrics['accuracy']:.4f}")
            self.logger.info(f"  Training F1: {train_metrics['f1']:.4f}")
            self.logger.info(f"  Validation Loss: {avg_val_loss:.4f}")
            self.logger.info(f"  Validation Accuracy: {val_metrics['accuracy']:.4f}")
            self.logger.info(f"  Validation F1: {val_metrics['f1']:.4f}")
            
            # Save training history
            epoch_history = {
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'train_accuracy': train_metrics['accuracy'],
                'train_f1': train_metrics['f1'],
                'train_precision': train_metrics['precision'],
                'train_recall': train_metrics['recall'],
                'val_loss': avg_val_loss,
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
                'val_precision': val_metrics['precision'],
                'val_recall': val_metrics['recall']
            }
            training_history.append(epoch_history)
            
            # Save best model
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                self.logger.info(f"New best model! F1: {best_f1:.4f}")
                
                # Save model and tokenizer
                model.save_pretrained(os.path.join(self.output_dir, 'best_model'))
                tokenizer.save_pretrained(os.path.join(self.output_dir, 'best_model'))
        
        # Save final model
        model.save_pretrained(os.path.join(self.output_dir, 'final_model'))
        tokenizer.save_pretrained(os.path.join(self.output_dir, 'final_model'))
        
        # Save training history as CSV
        history_df = pd.DataFrame(training_history)
        csv_path = os.path.join(self.output_dir, 'training_history.csv')
        history_df.to_csv(csv_path, index=False)
        self.logger.info(f"Training history saved to: {csv_path}")
        
        # Save configuration
        config = {
            'model_name': self.model_name,
            'max_length': self.max_length,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'num_epochs': self.num_epochs,
            'best_f1': best_f1,
            'training_date': datetime.now().isoformat()
        }
        
        with open(os.path.join(self.output_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        
        # Plot training curves
        self.logger.info("Generating training curves...")
        self._plot_training_curves(training_history)
        
        self.logger.info(f"Training completed! Best F1: {best_f1:.4f}")
        self.logger.info(f"Models saved to: {self.output_dir}")
        
        return model, tokenizer, training_history


def main():
    """Main function to run the training."""
    # Configuration
    config = {
        'csv_path': '../../data/labeled_emails.csv',
        'model_name': 'bert-base-uncased',
        'max_length': 512,
        'batch_size': 16,
        'learning_rate': 2e-5,
        'num_epochs': 3,
        'output_dir': './models/email_classifier'
    }
    
    # Initialize data loader
    print("Loading data...")
    data_loader = EmailDataLoader(
        csv_path=config['csv_path'],
        model_name=config['model_name'],
        max_length=config['max_length'],
        batch_size=config['batch_size']
    )
    
    # Get data loaders
    train_loader, val_loader = data_loader.get_data_loaders()
    
    # Get class weights for imbalanced dataset
    class_weights = data_loader.get_class_weights()
    
    # Initialize trainer
    trainer = EmailClassifierTrainer(
        model_name=config['model_name'],
        output_dir=config['output_dir'],
        max_length=config['max_length'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        num_epochs=config['num_epochs']
    )
    
    # Train the model
    model, tokenizer, history = trainer.train(train_loader, val_loader, class_weights)
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main() 