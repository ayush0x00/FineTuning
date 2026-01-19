"""
Full fine-tuning trainer for GPT-2.
Implements training loop from scratch using PyTorch.
"""

import os
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
import matplotlib.pyplot as plt


class FullFinetuneTrainer:
    """
    Trainer for full fine-tuning of GPT-2.
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        learning_rate=5e-5,
        weight_decay=0.01,
        device='mps' if torch.mps.is_available() else 'cpu',
        gradient_accumulation_steps=1
    ):
        """
        Args:
            model: GPT2Wrapper model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            learning_rate: Learning rate
            weight_decay: Weight decay for AdamW
            device: Device to train on
            gradient_accumulation_steps: Steps to accumulate gradients
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # Optimizer - using AdamW (same as in transformers)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Track history
        self.train_losses = []
        self.val_losses = []
        self.train_perplexities = []
        self.val_perplexities = []
        
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for i, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(input_ids, attention_mask, labels)
            loss = outputs['loss']
            
            # Normalize loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update weights every gradient_accumulation_steps
            if (i + 1) % self.gradient_accumulation_steps == 0:
                # Clip gradients to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item() * self.gradient_accumulation_steps})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self):
        """Validate on validation set."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask, labels)
                total_loss += outputs['loss'].item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def train(self, num_epochs, save_dir='checkpoints/full_finetune'):
        """
        Train the model.
        
        Args:
            num_epochs: Number of epochs to train
            save_dir: Directory to save checkpoints
        
        Returns:
            Training history dictionary
        """
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"Training on {self.device}")
        print(f"Number of training batches: {len(self.train_loader)}")
        print(f"Number of validation batches: {len(self.val_loader)}")
        print(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.train_loader.batch_size * self.gradient_accumulation_steps}\n")
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss = self.train_epoch()
            train_perplexity = torch.exp(torch.tensor(train_loss)).item()
            
            # Validate
            val_loss = self.validate()
            val_perplexity = torch.exp(torch.tensor(val_loss)).item()
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_perplexities.append(train_perplexity)
            self.val_perplexities.append(val_perplexity)
            
            print(f"\nTrain Loss: {train_loss:.4f} | Train Perplexity: {train_perplexity:.2f}")
            print(f"Val Loss: {val_loss:.4f} | Val Perplexity: {val_perplexity:.2f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = os.path.join(save_dir, 'best_model.pt')
                self.save_checkpoint(checkpoint_path, epoch, val_loss)
                print(f"Saved best model to {checkpoint_path}")
            
            # Save latest checkpoint
            checkpoint_path = os.path.join(save_dir, 'latest_model.pt')
            self.save_checkpoint(checkpoint_path, epoch, val_loss)
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_perplexities': self.train_perplexities,
            'val_perplexities': self.val_perplexities
        }
        
        history_path = os.path.join(save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"\nTraining complete! History saved to {history_path}")
        
        return history
    
    def save_checkpoint(self, path, epoch, val_loss):
        """Save model checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
        }, path)
    
    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return checkpoint['epoch'], checkpoint['val_loss']
    
    def plot_training_history(self, save_path=None):
        """Plot training history."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Plot losses
        ax1.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        ax1.plot(epochs, self.val_losses, 'r-', label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot perplexities
        ax2.plot(epochs, self.train_perplexities, 'b-', label='Train Perplexity')
        ax2.plot(epochs, self.val_perplexities, 'r-', label='Val Perplexity')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Perplexity')
        ax2.set_title('Training and Validation Perplexity')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Training plot saved to {save_path}")
        
        return fig


if __name__ == "__main__":
    # Quick test with dummy data
    print("Testing trainer setup...")
    
    from models.gpt2_model import load_model_and_tokenizer
    from utils.dataset import create_dataloaders
    
    # Load model and data
    model, tokenizer = load_model_and_tokenizer('gpt2')
    train_loader, val_loader = create_dataloaders(
        'data/train_qa.json',
        'data/val_qa.json',
        tokenizer,
        batch_size=2
    )
    
    # Create trainer
    trainer = FullFinetuneTrainer(
        model,
        train_loader,
        val_loader,
        learning_rate=5e-5
    )
    
    model.print_parameter_info()
    print("\nTrainer initialized successfully!")

