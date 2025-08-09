import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import pandas as pd
import numpy as np
from typing import List, Dict, Union
import json
import os


class EmailClassifier:
    """
    Email classifier for making predictions on new email data.
    """
    
    def __init__(self, model_path: str, device: str = None):
        """
        Initialize the email classifier.
        
        Args:
            model_path: Path to the trained model
            device: Device to use for inference ('cuda', 'cpu', or None for auto)
        """
        self.model_path = model_path
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model and tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Move model to device
        self.model.to(self.device)
        self.model.eval()
        
        # Load configuration if available
        self.config = self._load_config()
        
        print(f"Model loaded from {model_path}")
        print(f"Using device: {self.device}")
        
    def _load_config(self) -> Dict:
        """Load model configuration."""
        config_path = os.path.join(self.model_path, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
        return {}
    
    def preprocess_text(self, subject: str, snippet: str) -> str:
        """
        Preprocess text by combining subject and snippet.
        
        Args:
            subject: Email subject
            snippet: Email snippet
            
        Returns:
            Combined text
        """
        subject = str(subject) if subject else ""
        snippet = str(snippet) if snippet else ""
        return f"{subject} {snippet}".strip()
    
    def predict(self, text: str, return_probabilities: bool = False) -> Union[int, Dict]:
        """
        Make prediction on a single text.
        
        Args:
            text: Input text to classify
            return_probabilities: Whether to return probability scores
            
        Returns:
            Prediction (0 for negative, 1 for job application) or dict with probabilities
        """
        # Tokenize the text
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors='pt'
        )
        
        # Move inputs to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            prediction = torch.argmax(logits, dim=-1).item()
        
        if return_probabilities:
            return {
                'prediction': prediction,
                'probabilities': {
                    'negative': probabilities[0][0].item(),
                    'job_application': probabilities[0][1].item()
                }
            }
        
        return prediction
    
    def predict_batch(self, texts: List[str], return_probabilities: bool = False) -> List:
        """
        Make predictions on a batch of texts.
        
        Args:
            texts: List of input texts to classify
            return_probabilities: Whether to return probability scores
            
        Returns:
            List of predictions or dicts with probabilities
        """
        predictions = []
        
        for text in texts:
            pred = self.predict(text, return_probabilities)
            predictions.append(pred)
        
        return predictions
    
    def predict_emails(self, emails_data: List[Dict], return_probabilities: bool = False) -> List[Dict]:
        """
        Make predictions on a list of email dictionaries.
        
        Args:
            emails_data: List of dictionaries with 'subject' and 'snippet' keys
            return_probabilities: Whether to return probability scores
            
        Returns:
            List of dictionaries with predictions
        """
        results = []
        
        for email in emails_data:
            subject = email.get('subject', '')
            snippet = email.get('snippet', '')
            text = self.preprocess_text(subject, snippet)
            
            prediction = self.predict(text, return_probabilities)
            
            result = {
                'subject': subject,
                'snippet': snippet,
                'prediction': prediction
            }
            
            results.append(result)
        
        return results
    
    def predict_from_csv(self, csv_path: str, output_path: str = None) -> pd.DataFrame:
        """
        Make predictions on emails from a CSV file.
        
        Args:
            csv_path: Path to CSV file with 'subject' and 'snippet' columns
            output_path: Optional path to save results
            
        Returns:
            DataFrame with predictions
        """
        # Load data
        df = pd.read_csv(csv_path)
        
        # Ensure required columns exist
        required_columns = ['subject', 'snippet']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Make predictions
        results = []
        for _, row in df.iterrows():
            text = self.preprocess_text(row['subject'], row['snippet'])
            prediction = self.predict(text, return_probabilities=True)
            
            results.append({
                'subject': row['subject'],
                'snippet': row['snippet'],
                'prediction': prediction['prediction'],
                'probability_negative': prediction['probabilities']['negative'],
                'probability_job_application': prediction['probabilities']['job_application']
            })
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Save results if output path provided
        if output_path:
            results_df.to_csv(output_path, index=False)
            print(f"Results saved to {output_path}")
        
        return results_df
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            'model_path': self.model_path,
            'device': str(self.device),
            'config': self.config,
            'num_labels': self.model.config.num_labels
        }


def main():
    """Example usage of the EmailClassifier."""
    # Example usage
    model_path = "./models/email_classifier/best_model"  # Update with your model path
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first using the finetune.py script")
        return
    
    # Initialize classifier
    classifier = EmailClassifier(model_path)
    
    # Example predictions
    test_emails = [
        {
            "subject": "Job Application: Data Scientist",
            "snippet": "Thank you for applying for the Data Scientist position. We will review your application."
        },
        {
            "subject": "Monthly Newsletter",
            "snippet": "Check out our latest updates and features in this month's newsletter."
        },
        {
            "subject": "Application Update - Software Engineer",
            "snippet": "Hi, we have received your application for the Software Engineer role. Our team will review it shortly."
        }
    ]
    
    print("Making predictions on test emails...")
    results = classifier.predict_emails(test_emails, return_probabilities=True)
    
    for i, result in enumerate(results, 1):
        print(f"\nEmail {i}:")
        print(f"  Subject: {result['subject']}")
        print(f"  Snippet: {result['snippet'][:100]}...")
        print(f"  Prediction: {'Job Application' if result['prediction'] == 1 else 'Negative'}")
        if isinstance(result['prediction'], dict):
            print(f"  Probability (Job Application): {result['prediction']['probabilities']['job_application']:.3f}")
            print(f"  Probability (Negative): {result['prediction']['probabilities']['negative']:.3f}")


if __name__ == "__main__":
    main() 