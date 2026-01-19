"""
Evaluation utilities for fine-tuned models.
"""

import torch
import numpy as np
from tqdm import tqdm


def compute_perplexity(model, dataloader, device):
    """
    Compute perplexity on a dataset.
    
    Args:
        model: Model to evaluate
        dataloader: DataLoader for the dataset
        device: Device to run evaluation on
    
    Returns:
        perplexity: Perplexity score
    """
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing perplexity"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask, labels)
            loss = outputs['loss']
            
            # Count non-padding tokens
            num_tokens = (labels != -100).sum().item()
            
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    
    return perplexity


def evaluate_model(model, dataloader, device):
    """
    Evaluate model on a dataset.
    
    Args:
        model: Model to evaluate
        dataloader: DataLoader for the dataset
        device: Device to run evaluation on
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask, labels)
            total_loss += outputs['loss'].item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    perplexity = np.exp(avg_loss)
    
    return {
        'loss': avg_loss,
        'perplexity': perplexity
    }


def test_questions(model, tokenizer, questions, device, max_length=100):
    """
    Test model on a list of questions.
    
    Args:
        model: Model to test
        tokenizer: Tokenizer
        questions: List of question strings
        device: Device to run on
        max_length: Maximum generation length
    
    Returns:
        List of generated answers
    """
    model.eval()
    model = model.to(device)
    answers = []
    
    for question in questions:
        answer = model.generate_answer(
            question,
            tokenizer,
            max_length=max_length,
            temperature=0.7
        )
        answers.append(answer)
    
    return answers

