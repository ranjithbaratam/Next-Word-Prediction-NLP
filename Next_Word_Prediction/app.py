
import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Input

st.set_page_config(page_title="Next Word Prediction", page_icon="💡")

st.title("Next Word Prediction Using NLP")
st.write("Enter a sentence and predict the next possible words using LSTM.")

# Training dataset
default_text = """I love machine learning
I love natural language processing
I love programming in python
Python is a programming language
Machine learning is a part of artificial intelligence
Artificial intelligence is changing the world
Natural language processing helps computers understand language
I am learning artificial intelligence
I am learning python programming
Deep learning is a part of machine learning
The computer can understand human language
I like to learn new technologies
Data science is an interesting field
Python is easy to learn
I want to become a software engineer
Students are learning new skills
Technology is improving every day
We use computers for communication
NLP is used in chatbots
The future of technology is exciting
I enjoy learning new things
Machine learning uses data
A computer processes information
Python is useful for data science
I want to build an NLP project
"""

st.subheader("1. Training Sentences")
corpus = st.text_area(
    "Enter multiple sentences (one sentence per line):",
    value=default_text,
    height=180
)

st.subheader("2. Enter Your Sentence")
user_input = st.text_input(
    "Enter a sentence:",
    placeholder="Example: I love"
)

if st.button("Predict Next Word"):

    if not corpus.strip() or not user_input.strip():
        st.warning("Please enter training sentences and an input sentence.")

    else:
        with st.spinner("Training LSTM model..."):

            # Tokenization
            tokenizer = Tokenizer(oov_token="<OOV>")
            tokenizer.fit_on_texts(corpus.splitlines())

            sequences = []

            for sentence in corpus.splitlines():
                tokens = tokenizer.texts_to_sequences([sentence])[0]

                for i in range(1, len(tokens)):
                    sequences.append(tokens[:i + 1])

            # Padding
            max_len = max(len(seq) for seq in sequences)
            padded = pad_sequences(
                sequences,
                maxlen=max_len,
                padding="pre"
            )

            X = padded[:, :-1]
            y = padded[:, -1]

            vocab_size = len(tokenizer.word_index) + 1

            # Build LSTM model
            model = Sequential([
                Input(shape=(max_len - 1,)),
                Embedding(vocab_size, 32),
                LSTM(64),
                Dense(vocab_size, activation="softmax")
            ])

            model.compile(
                loss="sparse_categorical_crossentropy",
                optimizer="adam",
                metrics=["accuracy"]
            )

            # Train model
            history = model.fit(
                X, y,
                epochs=80,
                verbose=0
            )

        # Predict next word
        input_tokens = tokenizer.texts_to_sequences([user_input])[0]

        input_tokens = input_tokens[-(max_len - 1):]

        padded_input = pad_sequences(
            [input_tokens],
            maxlen=max_len - 1,
            padding="pre"
        )

        prediction = model.predict(padded_input, verbose=0)[0]

        # Get top 5 predictions
        top_words = np.argsort(prediction)[-5:][::-1]

        st.success("Prediction completed!")

        st.subheader("Predicted Next Words")

        for index in top_words:
            word = tokenizer.index_word.get(int(index))

            if word and word != "<OOV>":
                st.write(
                    f"**{word}** — {prediction[index] * 100:.2f}%"
                )

        st.info(
            f"Training accuracy: "
            f"{history.history['accuracy'][-1] * 100:.2f}%"
        )
