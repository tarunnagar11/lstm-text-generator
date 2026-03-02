# Text Generation with LSTM - Shakespeare

This repository contains an implementation of a text generation model using an LSTM (Long Short-Term Memory) neural network in TensorFlow/Keras. The model is trained on a public domain dataset of William Shakespeare's complete works.

## Dataset
The dataset used is `pg100.txt`, which contains Shakespeare's Complete Works from Project Gutenberg. 
- You can download the text directly from [Project Gutenberg - William Shakespeare](https://www.gutenberg.org/ebooks/100).
- Format: `.txt` (UTF-8 encoding).

## Requirements
- Python 3.7+
- TensorFlow 2.x
- NumPy

## How to Run
Run the Python script from your terminal:
```bash
python lstm_text_generator.py
```
The script will sequentially execute the following steps:
1. Load and preprocess the dataset.
2. Tokenize the text and prepare the input/output sequence pairs.
3. Build and compile the LSTM model.
4. Train the model (with early stopping and checkpoints).
5. Generate a sample of text based on a random seed sequence.

## Implementation Details

### 1. Dataset Loading and Preprocessing
The model reads the text and truncates the beginning to skip the Project Gutenberg header. We use TensorFlow's `Tokenizer`, which automatically:
- Converts all text to lowercase.
- Removes standard punctuation (`!"#$%&()*+,-./:;<=>?@[\\]^_\`{|}~\t\n`).
- Tokenizes the text into words instead of individual characters, creating a more robust vocabulary and faster convergence.

### 2. Model Design
The architecture uses a Sequential model consisting of:
- **Embedding Layer**: Converts the integer token mapping into dense vectors of fixed size, capturing semantic meaning.
- **LSTM Layer**: A recurrent layer designed to prevent the vanishing gradient problem and remember long-term dependencies in the sequence.
- **Dropout Layer**: Reduces overfitting by randomly settling a fraction of input units to 0 at each update.
- **Dense Layer with Softmax**: The output layer maps the LSTM output to the vocabulary size, returning a probability distribution for the next predicted word.

Loss function: `sparse_categorical_crossentropy` (since labels are not one-hot encoded, saving memory).
Optimizer: `Adam`.

### 3. Model Training
The dataset sequences are mapped to `(X, y)` pairs, where `X` is a sliding window of `sequence_length` words, and `y` is the immediate next word.
- **Train/Val Split**: 20% validation split.
- **Early Stopping**: Halts training if validation loss doesn't improve for a few epochs.
- **Model Checkpointing**: Saves the best version of the model (`best_lstm_model.keras`).

### 4. Text Generation 
Text is generated iteratively:
- Feed the model a seed string.
- The model predicts the probability of all vocabulary words.
- The word with the highest probability (`np.argmax`) is appended.
- The sliding window moves forward and the process repeats.

## Bonus: Architecture Experiments

During development, this structure was evaluated against a few alterations:
1. **Deeper Architecture (Stacked LSTMs)**: Adding a second LSTM layer `LSTM(128, return_sequences=True)` followed by `LSTM(128)` increases the model's capacity to understand very complex dependencies. However, it takes significantly longer to train and tends to overfit on smaller dataset slices without heavy dropout.
2. **Sequence Length**: Changing the context window from `50` to `30` speeds up training without completely confusing the model, but very short lengths (like `10`) result in grammatically repetitive text because there's not enough context to form complex thoughts.
3. **Word vs Character Level**: Implementing this as a character-level sequence requires a much smaller vocabulary (~65 characters) but a much longer sequence length (~150). Character-level models often invent non-existent "words" until trained for a massive number of epochs. Word-level models guarantee real words but struggle with Out-Of-Vocabulary (OOV) tokens.

## Output Samples
*Will be updated once the training script finishes generating sample text.*

---
*Note: The script limits the text corpus size and epochs slightly to ensure it can be run and evaluated in a reasonable timeframe on a standard local machine.*
