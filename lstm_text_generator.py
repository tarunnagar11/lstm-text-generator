import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os


def load_and_preprocess_data(file_path, num_words_to_use=200000):
    print("Loading dataset...")
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    text = text[10000:10000 + num_words_to_use]
    print(f"Loaded a text corpus of {len(text)} characters.")
    return text


def prepare_sequences(text, vocab_size=5000, seq_length=50):
    print("Tokenizing text and preparing sequences...")
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts([text])
    token_list = tokenizer.texts_to_sequences([text])[0]
    print(f"Total tokens in text: {len(token_list)}")

    sequences = []
    for i in range(seq_length, len(token_list)):
        seq = token_list[i-seq_length:i+1]
        sequences.append(seq)

    print(f"Total sequences generated: {len(sequences)}")
    sequences = np.array(sequences)

    X = sequences[:, :-1]
    y = sequences[:, -1]

    return X, y, tokenizer


def build_model(vocab_size, seq_length, embedding_dim=100, lstm_units=128):
    print("Designing the model architecture...")
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=seq_length),
        LSTM(lstm_units, return_sequences=False),
        Dropout(0.2),
        Dense(vocab_size, activation='softmax')
    ])

    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    return model


def build_deeper_model(vocab_size, seq_length, embedding_dim=100, lstm_units=128):
    print("Designing the deeper model architecture...")
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=seq_length),
        LSTM(lstm_units, return_sequences=True),
        Dropout(0.2),
        LSTM(lstm_units, return_sequences=False),
        Dropout(0.2),
        Dense(vocab_size, activation='softmax')
    ])

    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    return model


def generate_text(model, tokenizer, seed_text, seq_length, num_words_to_generate=50, temperature=1.0):
    result = seed_text
    print(f"\n--- Generating text ---")
    print(f"Seed [{seed_text}]")

    for _ in range(num_words_to_generate):
        token_list = tokenizer.texts_to_sequences([result])[0]
        token_list = pad_sequences([token_list], maxlen=seq_length, padding='pre')
        predicted_probs = model.predict(token_list, verbose=0)[0]

        predicted_probs = np.asarray(predicted_probs).astype('float64')
        predicted_probs = np.log(predicted_probs + 1e-7) / temperature
        exp_preds = np.exp(predicted_probs)
        predicted_probs = exp_preds / np.sum(exp_preds)

        predicted_index = np.random.choice(len(predicted_probs), p=predicted_probs)

        output_word = ""
        if predicted_index in tokenizer.index_word:
            output_word = tokenizer.index_word[predicted_index]

        result += " " + output_word

    return result


def main():
    file_path = 'pg100.txt'

    VOCAB_SIZE = 5000
    SEQ_LENGTH = 30
    EMBEDDING_DIM = 50
    LSTM_UNITS = 128
    EPOCHS = 5
    BATCH_SIZE = 128

    if not os.path.exists(file_path):
        print(f"Error: Dataset {file_path} not found.")
        return

    text = load_and_preprocess_data(file_path, num_words_to_use=300000)
    X, y, tokenizer = prepare_sequences(text, vocab_size=VOCAB_SIZE, seq_length=SEQ_LENGTH)

    effective_vocab_size = min(VOCAB_SIZE, len(tokenizer.word_index) + 1)

    models = {
        "Base Model": build_model(vocab_size=VOCAB_SIZE, seq_length=SEQ_LENGTH,
                                  embedding_dim=EMBEDDING_DIM, lstm_units=LSTM_UNITS),
        "Deeper Model": build_deeper_model(vocab_size=VOCAB_SIZE, seq_length=SEQ_LENGTH,
                                           embedding_dim=EMBEDDING_DIM, lstm_units=LSTM_UNITS)
    }

    trained_models = {}

    for model_name, model in models.items():
        print(f"\n--- Training {model_name} ---")
        filepath = f'best_{model_name.replace(" ", "_").lower()}.keras'
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True),
            ModelCheckpoint(filepath, monitor='val_loss', save_best_only=True)
        ]

        history = model.fit(X, y,
                            epochs=EPOCHS,
                            batch_size=BATCH_SIZE,
                            validation_split=0.2,
                            callbacks=callbacks)

        trained_models[model_name] = model

    print("\nStarting text generation experiments...")

    seeds = [
        "to be or not to be that is the question",
        "shall i compare thee to a summer's day",
        "now is the winter of our discontent made glorious summer"
    ]

    for seed in seeds:
        print(f"\n=== Prompts for Seed: '{seed}' ===")
        for model_name, model in trained_models.items():
            print(f"\n[{model_name} Output]")
            generated_text = generate_text(model, tokenizer, seed,
                                           seq_length=SEQ_LENGTH,
                                           num_words_to_generate=30,
                                           temperature=0.7)
            print(generated_text)


if __name__ == '__main__':
    main()