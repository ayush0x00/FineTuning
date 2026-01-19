"""
GPT-2 model wrapper for fine-tuning.
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class GPT2Wrapper(nn.Module):
    """
    Wrapper around HuggingFace's GPT-2 for easy fine-tuning.
    """

    def __init__(self, model_name="gpt2"):
        """
        Args:
            model_name: Name of the pretrained GPT-2 model
                       Options: 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'
        """
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model_name = model_name

    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        Forward pass.

        Args:
            input_ids: Token IDs (batch_size, seq_len)
            attention_mask: Attention mask (batch_size, seq_len)
            labels: Labels for language modeling (batch_size, seq_len)

        Returns:
            Dictionary with 'loss' and 'logits'
        """
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        )

        return {"loss": outputs.loss, "logits": outputs.logits}

    def generate_answer(self, question, tokenizer, max_new_tokens=50, temperature=0.7, 
                       num_beams=1, do_sample=True):
        """
        Generate an answer for a given question.

        Args:
            question: Question string
            tokenizer: GPT2Tokenizer instance
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature (higher = more random)
            num_beams: Number of beams for beam search (1 = greedy/sampling)
            do_sample: Whether to use sampling (False = greedy)

        Returns:
            Generated answer string
        """
        self.model.eval()

        # Format prompt matching training format
        prompt = f"Question: {question}\nAnswer:"

        # Tokenize
        encoding = tokenizer(prompt, return_tensors="pt", return_attention_mask=True)
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        # Get model device
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        # Generate
        with torch.no_grad():
            if do_sample:
                # Sampling-based generation (more diverse)
                output = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_k=50,
                    top_p=0.95,
                    repetition_penalty=1.2,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            else:
                # Beam search or greedy (more deterministic)
                output = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    do_sample=False,
                    early_stopping=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

        # Decode
        generated_text = tokenizer.decode(output[0], skip_special_tokens=True)

        # Extract answer part
        if "Answer:" in generated_text:
            answer = generated_text.split("Answer:", 1)[1].strip()
            # Stop at newline if present
            if "\n" in answer:
                answer = answer.split("\n")[0].strip()
        else:
            answer = generated_text.replace(prompt, "").strip()

        return answer

    def freeze_layers(self, num_layers_to_freeze):
        """
        Freeze the first N transformer layers.

        Args:
            num_layers_to_freeze: Number of layers to freeze from the bottom
        """
        for i, layer in enumerate(self.model.transformer.h):
            if i < num_layers_to_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.model.parameters():
            param.requires_grad = True

    def get_num_parameters(self, only_trainable=False):
        """
        Get the number of parameters in the model.

        Args:
            only_trainable: If True, count only trainable parameters

        Returns:
            Number of parameters
        """
        if only_trainable:
            return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.model.parameters())

    def print_parameter_info(self):
        """Print information about model parameters."""
        total_params = self.get_num_parameters(only_trainable=False)
        trainable_params = self.get_num_parameters(only_trainable=True)

        print(f"\nModel: {self.model_name}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")


def load_model_and_tokenizer(model_name="gpt2"):
    """
    Load GPT-2 model and tokenizer.

    Args:
        model_name: Name of the pretrained model

    Returns:
        model, tokenizer
    """
    model = GPT2Wrapper(model_name)
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)

    # Set padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


if __name__ == "__main__":
    # Quick test
    print("Loading GPT-2...")
    model, tokenizer = load_model_and_tokenizer("gpt2")
    model.print_parameter_info()

    # Test generation
    question = "The capital of france is?"
    print(f"\nTest generation:")
    print(f"Question: {question}")
    answer = model.generate_answer(question, tokenizer)
    print(f"Answer: {answer}")
