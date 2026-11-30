# CodeAlpha_MusicGeneration

AI Internship (CodeAlpha) – **Task 3: Music Generation with AI**

An LSTM neural network that learns note and chord patterns from MIDI files and generates new music.

## Pipeline
1. **Collect** MIDI data (classical/jazz) in `midi_songs/`
2. **Preprocess** with `music21` – extract notes and chords, map to integers, build sequences of length 50
3. **Model** – Embedding → LSTM(256) → LSTM(256) → Dense → Softmax
4. **Train** on the sequences (predict the next note)
5. **Generate** new sequences with temperature sampling and **convert to MIDI** (`output.mid`)

## Setup
```
pip install -r requirements.txt
```
Add `.mid` files into `midi_songs/` (e.g. Kaggle "Classical Music MIDI").

## Run
```
python music_gen.py train
python music_gen.py generate
```
Play `output.mid` in VLC or any MIDI player.

## Tech
Python, TensorFlow/Keras, music21, NumPy
