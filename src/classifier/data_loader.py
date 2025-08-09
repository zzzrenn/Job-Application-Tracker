import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np


class EmailDataset(Dataset):
    """
    Custom Dataset for email classification.
    Combines subject and snippet fields for binary classification.
    """
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize the text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class EmailDataLoader:
    """
    Data loader for email classification task.
    Handles loading, preprocessing, and batching of email data.
    """
    
    def __init__(self, csv_path, model_name='bert-base-uncased', max_length=512, batch_size=16, test_size=0.2, random_state=42):
        self.csv_path = csv_path
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.test_size = test_size
        self.random_state = random_state
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Initialize label encoder
        self.label_encoder = LabelEncoder()
        
        # Load and preprocess data
        self._load_data()
        
    def _load_data(self):
        """Load and preprocess the email dataset."""
        # Read the CSV file
        df = pd.read_csv(self.csv_path)
        
        # Combine subject and snippet fields
        df['combined_text'] = df['subject'].fillna('') + ' ' + df['snippet'].fillna('')
        
        # Encode labels: 'job application' -> 1, 'negative samples' -> 0
        df['label'] = df['label'].map({'job application': 1, 'negative samples': 0})
        
        # Remove rows with missing labels
        df = df.dropna(subset=['label', 'combined_text'])
        
        # Split the data
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            df['combined_text'].tolist(),
            df['label'].tolist(),
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=df['label']
        )
        
        # Create datasets
        self.train_dataset = EmailDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        self.val_dataset = EmailDataset(val_texts, val_labels, self.tokenizer, self.max_length)
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        print(f"Dataset loaded:")
        print(f"  Training samples: {len(self.train_dataset)}")
        print(f"  Validation samples: {len(self.val_dataset)}")
        print(f"  Unique labels: {df['label'].unique()}")
        
    def get_data_loaders(self):
        """Return training and validation data loaders."""
        return self.train_loader, self.val_loader
    
    def get_datasets(self):
        """Return training and validation datasets."""
        return self.train_dataset, self.val_dataset
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced dataset."""
        labels = []
        for i in range(len(self.train_dataset)):
            item = self.train_dataset[i]
            labels.append(item['labels'].item())
        
        # Count occurrences of each class
        unique, counts = np.unique(labels, return_counts=True)
        
        # Calculate class weights
        total_samples = len(labels)
        class_weights = total_samples / (len(unique) * counts)
        
        return torch.tensor(class_weights, dtype=torch.float) 