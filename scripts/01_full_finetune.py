import sys
import os
import torch
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.abspath(".."))

from models.gpt2_model import load_model_and_tokenizer
from utils.dataset import create_dataloaders
from training.full_finetune import FullFinetuneTrainer


def setup_device():
    """Setup and return the appropriate device (MPS, CUDA, or CPU)."""
    print(f"PyTorch version: {torch.__version__}")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using device: MPS (Apple Silicon)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA - {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(f"Using device: CPU")

    return device


def load_model_and_data(device, batch_size=4, max_length=128, use_extended=True):
    """Load model, tokenizer, and dataloaders."""
    print("\nLoading GPT-2 model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer("gpt2")
    model.to(device)

    print("\nModel information:")
    model.print_parameter_info()

    # Choose dataset
    if use_extended:
        train_file = "../data/train_qa_extended.json"
        val_file = "../data/val_qa_extended.json"
        print(f"\n✓ Using EXTENDED dataset")
    else:
        train_file = "../data/train_qa.json"
        val_file = "../data/val_qa.json"
        print(f"\n⚠️  Using SMALL dataset (only for testing)")

    print(f"Loading datasets (batch_size={batch_size}, max_length={max_length})...")
    train_loader, val_loader = create_dataloaders(
        train_file=train_file,
        val_file=val_file,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
    )

    print(f"Training batches: {len(train_loader)}")
    print(f"Training samples: {len(train_loader) * batch_size}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Validation samples: {len(val_loader) * batch_size}")

    return model, tokenizer, train_loader, val_loader


def inspect_sample(train_loader, tokenizer):
    """Inspect and display a sample batch."""
    print("\n" + "=" * 50)
    print("SAMPLE INSPECTION")
    print("=" * 50)

    sample_batch = next(iter(train_loader))

    print("\nBatch shapes:")
    print(f"  Input IDs: {sample_batch['input_ids'].shape}")
    print(f"  Attention Mask: {sample_batch['attention_mask'].shape}")
    print(f"  Labels: {sample_batch['labels'].shape}")

    print("\nDecoded sample:")
    sample_text = tokenizer.decode(
        sample_batch["input_ids"][0], skip_special_tokens=True
    )
    print(sample_text)


def test_model(model, tokenizer, questions, phase="pretrained", use_beam_search=True):
    """Test model on a set of questions."""
    print("\n" + "=" * 50)
    print(f"TESTING {phase.upper()} MODEL")
    if use_beam_search:
        print("(Using beam search for deterministic output)")
    else:
        print("(Using sampling for diverse output)")
    print("=" * 50 + "\n")

    for question in questions:
        if use_beam_search:
            # More deterministic, better for factual Q&A
            answer = model.generate_answer(
                question, tokenizer, max_new_tokens=30, do_sample=False, num_beams=5
            )
        else:
            # More diverse but less focused
            answer = model.generate_answer(
                question, tokenizer, max_new_tokens=30, temperature=0.7, do_sample=True
            )
        print(f"Q: {question}")
        print(f"A: {answer}\n")


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    learning_rate=5e-5,
    num_epochs=3,
    gradient_accumulation_steps=2,
):
    """Train the model and return training history."""
    print("\n" + "=" * 50)
    print("TRAINING")
    print("=" * 50)

    print(f"\nConfiguration:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
    print(
        f"  Effective batch size: {train_loader.batch_size * gradient_accumulation_steps}"
    )

    trainer = FullFinetuneTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        device=device,
    )

    print("\nStarting training...\n")
    history = trainer.train(
        num_epochs=num_epochs, save_dir="../checkpoints/full_finetune"
    )

    return trainer, history


def visualize_training(
    trainer, save_path="../checkpoints/full_finetune/training_plot.png"
):
    """Plot and display training curves."""
    print("\n" + "=" * 50)
    print("TRAINING VISUALIZATION")
    print("=" * 50 + "\n")

    fig = trainer.plot_training_history(save_path=save_path)
    plt.show()


def main():
    """Main execution function."""
    # Configuration
    USE_EXTENDED_DATASET = True  # Set to False to use small 14-sample dataset
    BATCH_SIZE = 4
    MAX_LENGTH = 128
    LEARNING_RATE = 5e-5
    NUM_EPOCHS = 10  # Reduced to prevent overfitting
    GRADIENT_ACCUMULATION_STEPS = 2

    # Test questions
    test_questions = [
        "What is the capital of France?",
        "Who wrote Romeo and Juliet?",
        "What is the speed of light?",
    ]

    # Setup
    device = setup_device()

    # Load model and data
    model, tokenizer, train_loader, val_loader = load_model_and_data(
        device, BATCH_SIZE, MAX_LENGTH, use_extended=USE_EXTENDED_DATASET
    )

    # Inspect sample
    inspect_sample(train_loader, tokenizer)

    # Test pretrained model
    test_model(
        model, tokenizer, test_questions, phase="pretrained", use_beam_search=True
    )

    # Train model
    trainer, history = train_model(
        model,
        train_loader,
        val_loader,
        device,
        LEARNING_RATE,
        NUM_EPOCHS,
        GRADIENT_ACCUMULATION_STEPS,
    )

    # Visualize training
    visualize_training(trainer)

    # Test fine-tuned model
    test_model(
        model, tokenizer, test_questions, phase="fine-tuned", use_beam_search=True
    )

    # Test custom question
    print("\n" + "=" * 50)
    print("CUSTOM QUESTION TEST")
    print("=" * 50 + "\n")
    custom_question = "What is the largest ocean on Earth?"
    answer = model.generate_answer(
        custom_question, tokenizer, max_new_tokens=30, do_sample=False, num_beams=5
    )
    print(f"Q: {custom_question}")
    print(f"A: {answer}")

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)


if __name__ == "__main__":
    main()
