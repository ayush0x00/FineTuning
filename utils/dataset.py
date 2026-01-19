"""
Custom PyTorch Dataset class for GPT-2 QA fine-tuning.
"""

import json
import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer


class QADataset(Dataset):
    """
    Dataset for Question-Answer pairs formatted for GPT-2.
    """
    
    def __init__(self, data_file, tokenizer, max_length=256):
        """
        Args:
            data_file: Path to JSON file with QA pairs
            tokenizer: GPT2Tokenizer instance
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        
        # Set padding token (GPT-2 doesn't have one by default)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        qa_pair = self.data[idx]
        
        # Format as: Question: ... Answer: ...
        text = f"Question: {qa_pair['question']}\nAnswer: {qa_pair['answer']}"
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()
        
        # For language modeling, labels are the same as input_ids
        # We'll mask padding tokens in the loss calculation
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # Ignore padding in loss
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def create_dataloaders(train_file, val_file, tokenizer, batch_size=4, max_length=256):
    """
    Create train and validation dataloaders.
    
    Args:
        train_file: Path to training data JSON
        val_file: Path to validation data JSON
        tokenizer: GPT2Tokenizer instance
        batch_size: Batch size for training
        max_length: Maximum sequence length
    
    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader
    
    train_dataset = QADataset(train_file, tokenizer, max_length)
    val_dataset = QADataset(val_file, tokenizer, max_length)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Set to 0 to avoid multiprocessing issues
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Quick test
    from transformers import GPT2Tokenizer
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    dataset = QADataset('data/train_qa.json', tokenizer)
    
    print(f"Dataset size: {len(dataset)}")
    print(f"\nSample item:")
    sample = dataset[0]
    print(f"Input IDs shape: {sample['input_ids'].shape}")
    print(f"Attention mask shape: {sample['attention_mask'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")
    print(f"\nDecoded text:\n{tokenizer.decode(sample['input_ids'])}")

