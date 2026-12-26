# Paper book

A whole book on one printed sheet of codes, read back with a phone camera.

**Open the app: https://tiraic.github.io/paper-book/**

- **Make a sheet:** choose a book as a plain text file, or paste the text. The app compresses it and lays out a sheet of codes to print.
- **Read a sheet:** point the phone's camera at the codes, or choose photos of them. The book is rebuilt exactly, letter for letter.

Everything runs on the device. Nothing is uploaded, and after the first visit the app also opens without internet. The "Add to Home Screen" button ("Add to Desktop" on a computer) gives it its own icon.

## How small

| Book | Text | Compressed | Bits per letter | Standard QR codes (2.9 KB) | Dense codes (9.0 KB) |
|---|---|---|---|---|---|
| Alice's Adventures in Wonderland | 149,168 B | 26,145 B | 1.40 | 9 | 3 |
| The Great Gatsby | 277,761 B | 54,852 B | 1.58 | 19 | 7 |

For comparison, zip needs 2.7 to 3.0 bits per letter on these books, and xz 2.4 to 2.6. None of the test books were used in training.

## How it works

- **Compression** (`src/engine.js`, `tools/tacho5.cpp`): a context-mixing model in the style of PAQ, with an arithmetic coder. About 20 context models (letters, words, sentence position), three match models and a set of mixers predict each bit. A small 2-layer LSTM with 192 cells (0.8 MB in 8 bits) joins the mix and keeps learning while it reads. Before every book the model reads a built-in English sample, so it starts out knowing English. The browser version computes in 32-bit floats step for step like the C++ program, so both produce identical files.
- **Codes** (`src/qrgen.js`, `src/qrread.js`): standard QR up to version 40, plus larger versions 55, 70, 85 and 100 that only this app reads (5.7 to 17.8 KB each). The reader is written from scratch. It uses every alignment mark to correct for bent or tilted paper, and Reed-Solomon to correct misread bytes.
- **Spare codes** (`src/spare.js`): Reed-Solomon across codes. With N spares, any N lost or unreadable codes can be rebuilt.
- **Colour** (`src/qrcolor.js`): three codes printed on top of each other in cyan, magenta and yellow, three times as much per code. This needs a good colour printer and good light.

## Building

`index.html` is one self-contained file. After changing anything in `src/` or `model/`, run:

```
python build.py
```

To compress on a computer: compile `tools/tacho5.cpp` (for example `g++ -O2 -o tacho5 tacho5.cpp`), put `network.bin` and `english.bin` from `model/` next to it, then run `tacho5 c book.txt book.t5`. `tools/sheet.py` makes the same sheets as a PDF (it needs reportlab).

`demo/alice.t5` is Alice's Adventures in Wonderland (public domain), compressed. Open it with "Open a .t5 file".

## AI crawlers

This site asks AI crawlers to stay away (`robots.txt`, `ai.txt` and `noai` tags), and the content may not be used to train AI models. Some crawlers ignore these requests.

## License

MIT, see LICENSE.
