import os
import argparse
import torch
from model import TinyDecoderOnlyTransformer, CharTokenizer

def main():
    # Setup argparse to handle command-line options
    # This allows users to customize their generation settings from the terminal.
    parser = argparse.ArgumentParser(description="Generate text using the trained tiny decoder-only transformer.")
    parser.add_argument("--prompt", type=str, default="Hello from jordan river", help="Starting prompt for text generation.")
    parser.add_argument("--max_tokens", type=int, default=200, help="Maximum number of new tokens to generate.")
    parser.add_argument("--temp", type=float, default=0.8, help="Temperature for sampling (higher = more creative/random).")
    parser.add_argument("--top_k", type=int, default=10, help="Top-k filtering limit (0 or negative to disable filtering).")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(os.path.dirname(__file__), "model.pth"), help="Path to checkpoint.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for deterministic generation.")
    args = parser.parse_args()

    # Set manual seed if specified
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    # Determine CPU or GPU device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Check if the model checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file '{args.checkpoint}' not found.")
        print("Please run 'train.py' first in this folder to train the model and save the checkpoint.")
        return

    print(f"Loading checkpoint from '{args.checkpoint}' on {device}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # 1. Reconstruct Tokenizer
    # We load the exact character set we saved during training. If we used a different
    # vocabulary set, the token IDs would mismatch, resulting in scrambled text.
    chars = checkpoint['chars']
    tokenizer = CharTokenizer("".join(chars))

    # 2. Reconstruct Model Configuration
    # We read n_embd, n_head, n_layer, and block_size that were saved in the checkpoint.
    # The neural network must have the exact same layer shapes as when it was trained.
    model_kwargs = checkpoint['model_kwargs']
    model = TinyDecoderOnlyTransformer(
        vocab_size=len(chars),
        n_embd=model_kwargs['n_embd'],
        n_head=model_kwargs['n_head'],
        n_layer=model_kwargs['n_layer'],
        block_size=model_kwargs['block_size'],
        dropout=0.0 # Set dropout to 0.0 because we are only evaluating/generating, not training
    )
    
    # 3. Load Trained Weights
    # Load all the learned parameter values (weights and biases) into the model.
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    # 4. Set to Evaluation Mode
    # This disables dropout layers, ensuring our generation predictions are stable.
    model.eval()

    print(f"Generating from prompt: \"{args.prompt}\"")
    print("-" * 50)

    # 5. Preprocess the prompt
    # Check for Out-of-Vocabulary (OOV) characters and warn the user
    oov_chars = [ch for ch in args.prompt if ch not in tokenizer.char_to_id]
    if oov_chars:
        unique_oov = sorted(list(set(oov_chars)))
        print(f"Warning: The following characters in your prompt are not in the vocabulary and will be ignored: {unique_oov}")

    # Convert prompt text into numerical token IDs.
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        # If none of the characters in the prompt exist in the training vocabulary,
        # we start with a default starting token ID.
        prompt_ids = [0]
    
    # Wrap the IDs in a 2D tensor batch: shape (1, T)
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    
    # Map top_k <= 0 to None to disable top_k filtering
    top_k = args.top_k if args.top_k > 0 else None

    # 6. Run the Autoregressive Sampling Loop
    generated_ids = model.generate(
        context,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_k=top_k
    )
    
    # 7. Decode output IDs back to characters and display it
    result_text = tokenizer.decode(generated_ids[0].tolist())
    print(result_text)
    print("-" * 50)

if __name__ == "__main__":
    main()
