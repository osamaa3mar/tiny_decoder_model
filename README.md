# 🚀 Tiny Decoder-Only Transformer Model (A Beginner's Guide)

Welcome! This folder contains a self-contained, heavily commented implementation of a **decoder-only Transformer** model, mimicking the architecture behind GPT (Generative Pre-trained Transformer) models. 

This guide breaks down how a Transformer works, step-by-step, using the code in this directory.

---

## 📂 File Directory

* **[model.py](model.py)**: Contains the architecture classes (attention, MLP, residual normalization, logits head, and tokenizer).
* **[train.py](train.py)**: Prepares training data, sets up batching, runs training iterations using backpropagation, and saves checkpoints.
* **[generate.py](generate.py)**: Loads saved models to generate new text from a custom prompt.
* **`input.txt`**: A small synthetic dataset that the model learns from (automatically created when you run `train.py`). (Ignored by Git)
* **`model.pth`**: The saved weights checkpoint of the trained model. (Ignored by Git)
* **`.gitignore`**: Configured to ignore binary model files, generated datasets, and Python caches.
* **`requirements.txt`**: Declares required Python libraries (e.g., PyTorch).
* **`LICENSE`**: MIT open-source license template.

---

## 🧠 Architectural Mapping (Minimum Components)

Here is how the concepts map to the code:

### 1. Tokenizer
* **Where in code**: Class `CharTokenizer` in [model.py](model.py#L5)
* **What it does**: Computers don't read characters; they read numbers. A tokenizer assigns a unique integer ID to each character in our vocabulary (e.g., `'L'` becomes `21`, `'e'` becomes `30`). 
  * `encode()`: Converts `"Leo"` to `[21, 30, 37]`.
  * `decode()`: Converts `[21, 30, 37]` back to `"Leo"`.

### 2. Embedding Layer
* **Where in code**: `wte` (Token Embeddings) and `wpe` (Position Embeddings) inside `TinyDecoderOnlyTransformer` in [model.py](model.py#L144)
* **What it does**: 
  * **Token Embeddings (`wte`)**: Converts each integer token ID into a dense list of numbers (a vector). Similar characters or words get grouped closer together in vector space.
  * **Position Embeddings (`wpe`)**: Transformers process all tokens at once, so they have no natural sense of word order. We add a position vector to each token vector so the model knows where each character resides in the sequence (e.g., position 0 vs. position 5).

### 3. Causal Self-Attention
* **Where in code**: Class `CausalSelfAttention` in [model.py](model.py#L42)
* **What it does**: 
  * **Queries (Q)**: What information each token is seeking.
  * **Keys (K)**: What information each token can offer.
  * **Values (V)**: The actual content representing each token.
  * **Causal Masking**: We use a lower-triangular matrix (`bias`) to block out future tokens by setting their similarity scores to $-\infty$. This ensures that when predicting the next token, the model only looks at past context (it cannot "peek" ahead).
  * **Multi-Head**: We split the embedding size into multiple parallel paths ("heads"). Different heads focus on different relationships (e.g., one head handles punctuation, another handles subject-verb pairings).

### 4. MLP (Multi-Layer Perceptron)
* **Where in code**: Class `MLP` in [model.py](model.py#L101)
* **What it does**: While attention lets tokens exchange information, the MLP block is where each token processes its individual information. It expands the vector size to four times its original size, applies a GELU non-linear activation function, and compresses it back. This allows the model to compute complex, non-linear logic.

### 5. Residual Connections
* **Where in code**: Lines `x = x + self.attn(...)` and `x = x + self.mlp(...)` in [Block](model.py#L124)
* **What it does**: Rather than feeding inputs strictly through block transformations, we add the original input to the output of the block ($x + f(x)$). This acts as a "gradient highway," allowing learning signals to flow directly through the network without fading, which makes deep networks trainable.

### 6. Normalization
* **Where in code**: Class `LayerNorm` in [model.py](model.py#L22)
* **What it does**: Normalization keeps the value distributions inside the network stable. For every token vector, it forces values to have a mean of 0 and a variance of 1, and then scales/shifts them by learnable parameters (gamma and beta). We perform normalization *before* feeding data into layers (Pre-LayerNorm).

### 7. Logits Head
* **Where in code**: `lm_head` in [model.py](model.py#L159)
* **What it does**: Projects the final hidden states of the transformer back into scores (logits) for each character in the vocabulary.

### 8. Sampling Loop
* **Where in code**: Method `generate` in [model.py](model.py#L201)
* **What it does**:
  * Predicts probabilities for the next character.
  * Scales probabilities using **Temperature** (higher = more random/creative, lower = more predictable).
  * Limits choices to the top candidates using **Top-K** filtering.
  * Picks the character, appends it to the context, and repeats.

---

## 🏃 How to Run the Code

### 1. Initial Setup
Set up a clean virtual environment and install the required dependencies:
```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows (Command Prompt/PowerShell):
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Training the Model
Run `train.py` from your terminal:
```bash
python train.py
```
*What happens:*
1. The script checks for `input.txt` (a story about a boy named Leo) and creates it if not found.
2. It trains the model for 1,000 steps on GPU (if CUDA is available) or CPU.
3. Every 100 steps, it prints the train/validation loss and generates a text sample.
4. It saves the final parameters to `model.pth`.

### 3. Generating Text
Run `generate.py` to prompt the model and generate text:
```bash
python generate.py --prompt "Once upon a time" --max_tokens 150 --temp 0.7 --top_k 5
```
*Parameters you can tweak:*
* `--prompt`: The starting text sequence.
* `--max_tokens`: Number of characters to generate.
* `--temp`: Sampling temperature (e.g., `0.2` for strict repetitions, `1.2` for creative/chaotic outputs).
* `--top_k`: Restricts choices to the top `K` most probable characters. Set to `0` (or negative) to disable filtering.
* `--seed`: Set an integer (e.g., `--seed 42`) for deterministic, reproducible generation.

---

## 🐙 How to Push this Model to GitHub

If you want to push this directory to a new GitHub repository, follow these commands:

1. **Initialize Git and Stage Files**
   ```bash
   # Initialize Git
   git init

   # Stage all files (respects .gitignore automatically)
   git add .

   # Commit your changes
   git commit -m "Initial commit: Prep tiny decoder model for GitHub"
   ```

2. **Add Remote and Push**
   Create a new, empty repository on GitHub (without initializing with a README, gitignore, or license). Then run:
   ```bash
   # Rename default branch to main
   git branch -M main

   # Link your GitHub repository (replace with your URL)
   git remote add origin https://github.com/your-username/tiny-decoder-model.git

   # Push to GitHub
   git push -u origin main
   ```
