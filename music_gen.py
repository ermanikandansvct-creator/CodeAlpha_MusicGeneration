"""Task 3 - Music Generation with an LSTM (music21 + TensorFlow/Keras).

Usage:
  python music_gen.py train      # parse midi_songs/*.mid, train, save model + vocab
  python music_gen.py generate   # create output.mid from the trained model
Put classical/jazz .mid files in ./midi_songs (e.g. Classical Piano MIDI dataset on Kaggle).
"""
import glob
import pickle
import sys
from pathlib import Path

import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.callbacks import ModelCheckpoint

SEQ_LEN = 50
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "music_model.keras"
VOCAB_PATH = BASE_DIR / "vocab.pkl"
MIDI_DIR = BASE_DIR / "midi_songs"
OUTPUT_PATH = BASE_DIR / "output.mid"

def get_notes(max_files=60):
    notes = []
    midi_files = sorted(str(path) for path in MIDI_DIR.glob("*.mid"))[:max_files]
    if not midi_files:
        raise FileNotFoundError(
            f"No MIDI files found in {MIDI_DIR}. Add one or more .mid files and try again."
        )

    for f in midi_files:
        try:
            midi = converter.parse(f)
        except Exception as exc:
            print(f"Skipping {Path(f).name}: {exc}")
            continue
        parts = instrument.partitionByInstrument(midi)
        elems = parts.parts[0].recurse() if parts else midi.flat.notes
        for e in elems:
            if isinstance(e, note.Note):
                notes.append(str(e.pitch))
            elif isinstance(e, chord.Chord):
                notes.append(".".join(str(n) for n in e.normalOrder))
    if not notes:
        raise ValueError("No notes or chords could be extracted from the MIDI files.")
    print(f"Collected {len(notes)} notes/chords")
    return notes

def prepare(notes):
    vocab = sorted(set(notes))
    n2i = {n: i for i, n in enumerate(vocab)}
    if len(notes) <= SEQ_LEN:
        raise ValueError(
            f"Need more than {SEQ_LEN} extracted notes/chords to train; found {len(notes)}."
        )
    X, y = [], []
    for i in range(len(notes) - SEQ_LEN):
        X.append([n2i[n] for n in notes[i:i + SEQ_LEN]])
        y.append(n2i[notes[i + SEQ_LEN]])
    return np.array(X), np.array(y), vocab

def build(vocab_size):
    m = Sequential([
        Embedding(vocab_size, 128),
        LSTM(256, return_sequences=True), Dropout(0.3),
        LSTM(256), Dropout(0.3),
        Dense(256, activation="relu"),
        Dense(vocab_size, activation="softmax"),
    ])
    m.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
    return m

def train(epochs=50):
    notes = get_notes()
    X, y, vocab = prepare(notes)
    with VOCAB_PATH.open("wb") as vocab_file:
        pickle.dump({"vocab": vocab, "seed": notes[:SEQ_LEN]}, vocab_file)
    model = build(len(vocab))
    model.fit(X, y, epochs=epochs, batch_size=64,
              callbacks=[ModelCheckpoint(MODEL_PATH, monitor="loss", save_best_only=True)])
    print(f"Saved {MODEL_PATH} and {VOCAB_PATH}")

def sample(probs, temperature=1.0):
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")
    p = np.log(probs + 1e-9) / temperature
    p = np.exp(p) / np.sum(np.exp(p))
    return np.random.choice(len(p), p=p)

def generate(length=300, out=None):
    if length <= 0:
        raise ValueError("Generation length must be greater than zero.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}. Run 'train' first.")
    if not VOCAB_PATH.exists():
        raise FileNotFoundError(f"Vocabulary not found: {VOCAB_PATH}. Run 'train' first.")

    output = Path(out) if out else OUTPUT_PATH
    if not output.is_absolute():
        output = BASE_DIR / output

    model = load_model(MODEL_PATH)
    with VOCAB_PATH.open("rb") as vocab_file:
        d = pickle.load(vocab_file)
    vocab = d["vocab"]
    n2i = {value: i for i, value in enumerate(vocab)}
    seed = d.get("seed", vocab[:SEQ_LEN])
    seed = [n2i[value] for value in seed if value in n2i][-SEQ_LEN:]
    if len(seed) < SEQ_LEN:
        seed = (np.random.randint(0, len(vocab), SEQ_LEN).tolist()
                if len(seed) == 0 else
                (seed * ((SEQ_LEN + len(seed) - 1) // len(seed)))[:SEQ_LEN])
    pattern, result = seed, []
    for _ in range(length):
        probs = model.predict(np.array([pattern]), verbose=0)[0]
        idx = sample(probs, 0.9)
        result.append(vocab[idx])
        pattern = pattern[1:] + [idx]
    offset, out_notes = 0, []
    for s in result:
        if "." in s or s.isdigit():
            ch = chord.Chord([note.Note(int(x)) for x in s.split(".")])
            ch.offset = offset; ch.storedInstrument = instrument.Piano(); out_notes.append(ch)
        else:
            n = note.Note(s); n.offset = offset; n.storedInstrument = instrument.Piano(); out_notes.append(n)
        offset += 0.5
    stream.Stream(out_notes).write("midi", fp=str(output))
    print(f"Saved {output} - play it with any MIDI player (or convert to audio with FluidSynth).")

def main():
    command = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if command == "train":
        train()
    elif command == "generate":
        generate()
    else:
        print(__doc__)
        if command:
            raise SystemExit(f"Unknown command: {command}")

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}")
