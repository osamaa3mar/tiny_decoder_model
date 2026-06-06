import os
import torch
import torch.nn as nn
from model import TinyDecoderOnlyTransformer, CharTokenizer

# =====================================================================
# Hyperparameters (Configuration settings for our model and training)
# =====================================================================
batch_size = 32      # How many sequences we process at once in a single training step
block_size = 64      # Maximum sequence length (number of characters) the model can look at
max_iters = 1000     # Total training steps
eval_interval = 100  # How often we want to check validation loss and generate text samples
learning_rate = 1e-3 # Step size of the optimizer (how fast we update weights)
eval_iters = 50      # Number of batches we use to estimate validation loss (to reduce noise)
n_embd = 96          # Dimension of each character embedding vector
n_head = 4           # Number of attention heads working in parallel
n_layer = 4          # Number of Transformer blocks stacked on top of each other
dropout = 0.1        # Proportion of neural connections to randomly disable (for regularization)

# Set manual seed for reproducibility of random weight initialization and batching
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(1337)

# Check if a GPU is available, else default to training on the CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# =====================================================================
# Step 1: Prepare Training Dataset
# =====================================================================
# We check if 'input.txt' exists in the current folder. If not, we create it.
dataset_path = os.path.join(os.path.dirname(__file__), 'input.txt')
if not os.path.exists(dataset_path) or os.path.getsize(dataset_path) == 0:
    print("Creating training text file 'input.txt' in the subfolder...")
    # A simple, repeating narrative corpus about Leo the star explorer.
    # Repetition helps this tiny model memorize words and patterns very quickly on a CPU.
    story = (
        "Once upon a time, in a small village, there lived a young boy named Leo.\n"
        "Leo was a curious boy who loved stars. Every night, Leo looked up at the night sky.\n"
        "He dreamed of flying to the moon. One day, Leo built a small rocket out of cardboard boxes.\n"
        "He painted the rocket silver and gold. 'I am ready to fly!' Leo said.\n"
        "He sat inside his rocket and closed his eyes. 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, blast off!\n"
        "Leo opened his eyes and saw the earth from far away. The stars were shining bright.\n"
        "Leo laughed with joy. He was finally flying among the stars.\n"
    )
    with open(dataset_path, 'w', encoding='utf-8') as f:
        f.write(story * 30)

# Load the dataset
with open(dataset_path, 'r', encoding='utf-8') as f:
    text = f.read()

# =====================================================================
# Step 2: Initialize Tokenizer and Split Data
# =====================================================================
tokenizer = CharTokenizer(text)
vocab_size = tokenizer.vocab_size
print(f"Loaded {len(text)} characters. Unique vocabulary size: {vocab_size}")

# Encode the text into integer IDs, and store them as a PyTorch tensor
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

# Split data: 90% for training the model, 10% for testing (validation)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Robustness check: Ensure split sizes are larger than the model's block_size
if len(train_data) <= block_size or len(val_data) <= block_size:
    raise ValueError(
        f"Error: Dataset is too small ({len(data)} characters) for block_size={block_size}.\n"
        f"Training split size: {len(train_data)}, Validation split size: {len(val_data)}.\n"
        f"Please add more text to your dataset or reduce the block_size hyperparameter."
    )

def get_batch(split):
    """
    Generates a small batch of data for inputs (X) and targets (Y).
    
    If inputs X are:     [ 'O', 'n', 'c', 'e' ]
    Then targets Y are:  [ 'n', 'c', 'e', ' ' ]  <-- (The next character shifted by 1 index)
    """
    split_data = train_data if split == 'train' else val_data
    
    # Generate random starting positions for the batch
    ix = torch.randint(len(split_data) - block_size, (batch_size,))
    
    # Create input and target sequences
    x = torch.stack([split_data[i:i+block_size] for i in ix])
    y = torch.stack([split_data[i+1:i+block_size+1] for i in ix])
    
    # Move variables to active hardware (CPU or GPU)
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    """
    A helper function to calculate the average loss on train and validation data.
    `@torch.no_grad()` tells PyTorch not to calculate gradients, which saves memory and speed.
    """
    out = {}
    model.eval() # Set model to evaluation mode (turns off dropout)
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train() # Set model back to training mode (turns on dropout)
    return out

# =====================================================================
# Step 3: Initialize Model and Optimizer
# =====================================================================
model = TinyDecoderOnlyTransformer(
    vocab_size=vocab_size,
    n_embd=n_embd,
    n_head=n_head,
    n_layer=n_layer,
    block_size=block_size,
    dropout=dropout
)
model.to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,} weights.")

# AdamW is a standard optimizer that adjusts weights based on loss gradients.
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# =====================================================================
# Step 4: The Training Loop
# =====================================================================
print("Starting training...")
for iter in range(max_iters):

    # Periodically check validation progress and output generated samples
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss(model)
        print(f"Step {iter:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        
        # Test generation: start with character ID 0 (a default padding/start character)
        print("--- GENERATION SAMPLE ---")
        context = torch.zeros((1, 1), dtype=torch.long, device=device)
        generated_ids = model.generate(context, max_new_tokens=100)[0].tolist()
        print(tokenizer.decode(generated_ids))
        print("-------------------------")

    # 1. Fetch a batch of training inputs and targets
    xb, yb = get_batch('train')
    
    # 2. Forward pass: compute predictions (logits) and cross-entropy loss
    logits, loss = model(xb, yb)
    
    # 3. Reset previously calculated gradients to zero
    optimizer.zero_grad(set_to_none=True)
    
    # 4. Backward pass: compute loss gradients for all weights in the model
    loss.backward()
    
    # 5. Step optimizer: update weight values using the gradients
    optimizer.step()

# =====================================================================
# Step 5: Save Trained Checkpoint
# =====================================================================
# We package the model parameters (state_dict), the vocabulary characters,
# and configuration details. This makes loading it for inference very simple.
checkpoint = {
    'model_state_dict': model.state_dict(),
    'chars': tokenizer.chars,
    'model_kwargs': {
        'n_embd': n_embd,
        'n_head': n_head,
        'n_layer': n_layer,
        'block_size': block_size
    }
}
checkpoint_path = os.path.join(os.path.dirname(__file__), 'model.pth')
torch.save(checkpoint, checkpoint_path)
print(f"Training complete! Checkpoint saved to '{checkpoint_path}'.")
