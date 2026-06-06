import torch
import torch.nn as nn
from torch.nn import functional as F

class CharTokenizer:
    """
    A simple character-level tokenizer.
    Computers cannot understand text directly, so we map each character (like 'a', 'b', ' ')
    to a unique number (integer ID). 
    
    This class handles the conversion from text to numbers (encode) and numbers to text (decode).
    """
    def __init__(self, text: str):
        # Find all unique characters in the text, sort them, and list them
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars) # Total number of unique characters the model knows
        
        # Create look-up dictionaries:
        # char_to_id maps a character to its number ID (e.g., 'a' -> 12)
        self.char_to_id = {ch: i for i, ch in enumerate(self.chars)}
        # id_to_char maps a number ID back to its character (e.g., 12 -> 'a')
        self.id_to_char = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        """ Converts a string of text into a list of number IDs. """
        return [self.char_to_id[ch] for ch in text if ch in self.char_to_id]

    def decode(self, ids: list[int]) -> str:
        """ Converts a list of number IDs back into a string of text. """
        return "".join([self.id_to_char[i] for i in ids])


class LayerNorm(nn.Module):
    """
    Custom Layer Normalization (LayerNorm) layer.
    
    Why do we need it? 
    During training, values inside our network can get very large or very small, which makes
    learning unstable. LayerNorm standardizes the values across the embedding dimension (C).
    It adjusts the inputs to have a mean of 0 and variance of 1, and then applies learnable
    parameters (gamma and beta) to scale and shift the distribution.
    
    Formula:
    y = ((x - mean) / sqrt(variance + eps)) * gamma + beta
    """
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps # Small number to prevent division by zero
        
        # Gamma and Beta are parameters that the neural network learns during training.
        # Gamma scales the normalized data (starts at 1).
        self.gamma = nn.Parameter(torch.ones(dim))
        # Beta shifts the normalized data (starts at 0).
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        # x is a tensor of shape: (B, T, C)
        # B = Batch size (number of sequences processed in parallel)
        # T = Time/Sequence length (number of tokens in each sequence)
        # C = Channel/Embedding size (dimensionality of each token vector)
        
        # 1. Compute the average value (mean) for each token's embedding vector
        mean = x.mean(dim=-1, keepdim=True) # Shape: (B, T, 1)
        
        # 2. Compute the variance (how spread out values are) for each token's vector
        var = x.var(dim=-1, keepdim=True, unbiased=False) # Shape: (B, T, 1)
        
        # 3. Standardize and scale using gamma and shift using beta
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * normalized + self.beta


class CausalSelfAttention(nn.Module):
    """
    Causal Self-Attention Module.
    This is the core of the transformer that allows tokens to 'talk' to each other.
    
    Analogy:
    Each token produces three representations:
    1. Query (Q) - "What information am I looking for?"
    2. Key (K)   - "What information do I contain?"
    3. Value (V) - "The actual content I will share if someone attends to me."
    
    We compare Q and K (dot product) to see how much attention they should pay to each other.
    We apply a 'Causal Mask' so that tokens can ONLY look at past and current tokens,
    not future tokens (preventing cheating during training).
    """
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        # Ensure our embedding dimension splits perfectly across our multi-heads
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.n_embd = n_embd
        
        # Standard projection layer that computes Q, K, and V all in one go
        # It takes input of size n_embd and outputs size 3 * n_embd (split into Q, K, V later)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        
        # Output projection to blend head outputs back together
        self.c_proj = nn.Linear(n_embd, n_embd)
        
        # Regularization (helps prevent overfitting by randomly setting outputs to zero)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        
        # Register the causal mask: a lower-triangular matrix of 1s (past/present) and 0s (future).
        # We save this as a buffer so it is loaded with the model but isn't updated during training.
        self.register_buffer("bias", torch.tril(torch.ones(block_size, block_size))
                                    .view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.size() # Batch size, sequence length (Time), channels (Embedding dimensions)

        # 1. Project inputs to get Queries, Keys, and Values
        # self.c_attn(x) outputs shape (B, T, 3 * C). We split this into Q, K, and V of shape (B, T, C).
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        
        # 2. Reshape to split the C dimension into multiple attention heads
        # Output shape: (B, n_head, T, head_dimension) where head_dimension = C // n_head
        head_dim = C // self.n_head
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        # 3. Calculate attention weights (similarity scores):
        # We multiply Queries and Keys. Scale by 1/sqrt(head_dimension) to keep numbers manageable.
        # Shape of att: (B, n_head, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / (head_dim ** 0.5))
        
        # 4. Apply the causal mask:
        # For positions where the mask is 0 (future tokens), we fill the similarity score with -infinity.
        # When we apply softmax later, e^(-inf) becomes 0, so the model pays 0 attention to the future!
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        
        # 5. Convert scores to probabilities using Softmax
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        
        # 6. Gather values: multiply attention weights by Values (V)
        # Shape of y: (B, n_head, T, head_dimension)
        y = att @ v
        
        # 7. Concatenate all attention head outputs back into a single vector of shape (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 8. Final projection and dropout
        y = self.resid_drop(self.c_proj(y))
        return y


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (also called Feed-Forward Network).
    
    Why do we need it?
    While CausalSelfAttention helps tokens build context by talking to each other,
    the MLP block allows each token to process its own context individually.
    It acts as a local processor that updates token features.
    
    Structure:
    Linear (upscale to 4x size) -> Activation function (GELU) -> Linear (downscale back to original size) -> Dropout.
    """
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        # Expands the vector dimension by 4 times to give the model more processing space
        self.c_fc    = nn.Linear(n_embd, 4 * n_embd)
        self.gelu    = nn.GELU() # Non-linear activation function
        # Projects back to original embedding size
        self.c_proj  = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """
    A single Transformer Block.
    
    This bundles CausalSelfAttention and MLP together.
    It uses a Pre-LayerNorm design, meaning normalization is done BEFORE each block.
    
    Crucially, it uses "Residual Connections" (addition of the block's input to its output).
    This acts as a "gradient highway" during backpropagation, helping train deep models
    without losing gradient strength (preventing vanishing gradients).
    """
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        self.ln_1 = LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln_2 = LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        # x -> Normalize -> Attention -> Add back original input (Residual connection)
        x = x + self.attn(self.ln_1(x))
        # x -> Normalize -> MLP -> Add back current input (Residual connection)
        x = x + self.mlp(self.ln_2(x))
        return x


class TinyDecoderOnlyTransformer(nn.Module):
    """
    The main Decoder-Only Transformer (GPT-like) Model.
    
    How it works under the hood:
    1. Input token IDs are mapped to dense vectors in Token Embeddings (wte).
    2. Token positions (indices 0, 1, 2...) are mapped to vectors in Position Embeddings (wpe).
    3. Token and Position embeddings are added together.
    4. The combined vectors pass through a stack of Transformer Blocks.
    5. The final vectors are normalized and projected through a Logits Head to predict
       the probability of the next character in the vocabulary.
    """
    def __init__(self, vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=64, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size

        # ModuleDict holds our submodules in a clean structure
        self.transformer = nn.ModuleDict(dict(
            # wte: Word Token Embeddings: maps integers to size n_embd vectors
            wte = nn.Embedding(vocab_size, n_embd),
            # wpe: Word Position Embeddings: maps token positions (0 to block_size-1) to vectors
            wpe = nn.Embedding(block_size, n_embd),
            drop = nn.Dropout(dropout),
            # h: The stack of Transformer Blocks (layers)
            h = nn.ModuleList([Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]),
            # ln_f: Final LayerNorm layer
            ln_f = LayerNorm(n_embd),
        ))
        # lm_head: projects output vectors back to vocab_size logits (raw score predictions)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying:
        # GPT architectures use the same weights for the input embedding (wte) and the output head (lm_head).
        # This saves memory and aligns semantic representations.
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize network weights using a normal distribution with low deviation (improves initial stability)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        
        # Verify sequence length fits the model's capacity
        assert t <= self.block_size, f"Cannot forward sequence of length {t}, block size limit is {self.block_size}"
        
        # Generate position numbers: [0, 1, 2, ..., t-1]
        pos = torch.arange(0, t, dtype=torch.long, device=device) # Shape: (t)

        # 1. Fetch token vectors and position vectors
        tok_emb = self.transformer.wte(idx) # Shape: (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # Shape: (t, n_embd) (broad-casted across batches)
        
        # 2. Add embeddings together and apply dropout
        x = self.transformer.drop(tok_emb + pos_emb)
        
        # 3. Process through all block layers
        for block in self.transformer.h:
            x = block(x)
            
        # 4. Final normalization
        x = self.transformer.ln_f(x)
        
        # 5. Project hidden states back to vocabulary scores (logits)
        logits = self.lm_head(x) # Shape: (b, t, vocab_size)
        
        # 6. If targets are provided, calculate CrossEntropyLoss (how wrong the model's predictions are)
        loss = None
        if targets is not None:
            # We flatten logits to (B * T, vocab_size) and targets to (B * T) to calculate loss
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Autoregressive text generation.
        Starting with a prompt token sequence idx (size B, T), it predicts the next token,
        appends it to the prompt, and feeds it back into the model to predict the next one.
        """
        for _ in range(max_new_tokens):
            # If the growing text exceeds block_size, slice it (keep only the last block_size tokens)
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            
            # 1. Forward pass to predict logits
            logits, _ = self(idx_cond)
            
            # 2. Extract logits only for the last token and divide by temperature
            # Temperature scales logits:
            # - Temp > 1.0 makes probability distributions flatter (more random/creative).
            # - Temp < 1.0 makes distributions peakier (more deterministic/focused).
            logits = logits[:, -1, :] / temperature
            
            # 3. Apply top-k filtering (optional):
            # Keeps only the k most likely tokens. Prunes away less likely tokens by setting
            # their score to -infinity so they are never chosen.
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                
            # 4. Convert scores to probabilities
            probs = F.softmax(logits, dim=-1)
            
            # 5. Sample from the probability distribution (like rolling a weighted die)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            # 6. Append the sampled token to our running sequence
            idx = torch.cat((idx, idx_next), dim=1)
            
        return idx
