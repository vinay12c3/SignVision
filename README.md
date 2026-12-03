# SignVision: Real-Time Sign Language Conversion

SignVision watches **Indian Sign Language (ISL)** through an ordinary webcam and writes it out as text in real
time, with optional speech output. It recognises

- **letters and numbers** (A–Z, 1–9) held still, one frame at a time, and
- **words** (hello, thank you, …) from about 2 seconds of hand movement, and
- **whole sentences** (56 everyday sentences such as "Had your food?", "Bring water for me.") signed in
  one movement, for a two-way **Conversation**: Person A signs, Person B answers by voice (offline speech-to-text).

Everything runs locally on a normal laptop (no GPU, no paid APIs) using only open-source tools.

---

## 1. Install and run (Windows)

You need **Miniconda** and an internet connection. Nothing else: Python, Node.js and every library are
installed by `run.bat` itself.

1. Install Miniconda: <https://docs.conda.io/en/latest/miniconda.html> (Windows 64-bit installer, default options).
2. Download or clone this project folder, e.g. to `D:\signvision`.
3. Double-click **`run.bat`**, or run it in Anaconda Prompt / PowerShell:

   ```bat
   cd D:\signvision
   .\run.bat
   ```

That is the only command. The first run installs everything (about 1.5 GB, 5–15 minutes); after that it
starts in seconds, and after a `git pull` it installs only what changed. Your browser opens
**<http://localhost:8000>**. Keep the black window open while you use the app; close it to stop.

Use **Chrome or Edge**, and allow camera access when the browser asks.

> Linux / macOS / WSL: `./setup.sh` once, then `./run.sh`.

## 2. Using the app

| Page | What it does |
|---|---|
| **Translate** | Live webcam translation. Choose *Letters* or *Words*. In letters mode, hold a sign until the ring fills; lower your hands to add a space. Buttons (or Space / Backspace keys) edit the text, *Speak* reads it aloud, *Save* stores it. |
| **Conversation** | Two people, one laptop. Person A signs a whole sentence (raise hands, sign, lower hands); nothing is shown while signing, then the sentence appears in the chat and is spoken aloud. Person B taps the mic and speaks; offline Whisper writes it into the chat. *Did you mean…* buttons appear when the app is unsure. |
| **Invite Person B (rooms)** | On Conversation, press **Invite Person B**. The laptop creates a room and a free, temporary internet link (Cloudflare Quick Tunnel, no account) with a QR code. Person B opens it on their own phone from anywhere: Person A's signed sentences appear there and are read aloud, and Person B replies by speaking or typing. The link only opens that chat; the rest of the app stays private. It ends when SignVision is closed. |
| **Sign guide** | Video of every sentence and word sign (from the datasets) and photos of every letter, so users can learn them. |
| **Photo or video** | Upload a photo (read as one letter) or a video (read as a sentence, words or letters). Shows the best match and the top 3 guesses with percentages, or "Not a sign the model knows" when the video is most likely a sign that isn't in the training data. |
| **Record and train** | Record your own examples of any sign with the camera, or upload videos of it, and train the models with one click. After training it shows how the new model reads each uploaded video (top 3 with percentages). |
| **History** | Saved translations: copy, speak or delete. |
| **About** | How the system works, model accuracy, comparison tables and all result figures. |

Both models come **pre-trained**, so the app works straight after the first run:

| Model | Trained on | Test accuracy |
|---|---|---|
| Letters and numbers (35 signs) | 42,667 public ISL images | 99.4 % |
| Words (9 greetings: hello, how are you, alright, good morning/afternoon/evening/night, thank you, pleased) | 190 INCLUDE videos from several signers | 95.4 % ± 3.8 (mean of 6 runs) |
| Sentences (56 ISL-CSLTR sentences + a "not a sign" class) | 448 videos, ~5 for training per sentence | 81.9 % incl. the "not a sign" class (90.3 % within top 3). Every Sign guide video is read correctly. The 45 corpus sentences the model could not recognise reliably were left out (see below). |

Only sentences the model recognises reliably are included. The other 45 ISL-CSLTR sentences (listed in
`backend/data/processed/sentence/dropped.json`) were misread or too unsure even on their own guide video, so they are
not in the model, the Sign guide or the lists. Any of them, or any new sentence, can be added on **Record and train**:
type it, record or upload 5+ videos, and train.

The test accuracy comes from a model trained on the training split only. The model the app ships is then trained once
more on every video (with only a few videos per sentence, holding a third back makes the app worse);
`--no-final` skips that step.

The sentence model is limited by data: the public corpus has only about 7 videos per sentence. Recording each
sentence 5–10 times on **Record and train → Sentences** (ideally by several team members) and retraining makes it
much more reliable for your own signing. For a demo, pick the sentences you need and record those.

The public data is already included in the repo as hand landmarks (`backend/data/processed/`, 16 MB), so
retraining always combines it with your own recordings.

## 3. Training on your own signs (recommended)

Models trained on one dataset often struggle with new people, cameras and rooms. Recording yourselves fixes that
and gives you original data for the paper.

1. Open **Record and train**, press *Start camera*, type your name under *Signer*.
2. Pick a sign, press *Record*. After a 3-2-1 countdown:
   - **Letters**: hold the sign for 3 s, moving it slightly.
   - **Words**: perform the whole sign once within 2.5 s.
3. Repeat. Aim for **5+ recordings per letter** and **15+ per word**, spread across all four team members.
   Also record **"No sign (idle)"** in Words mode (hands resting or moving naturally): it stops the app from typing
   random words when nobody is signing.
   Or pick a sign and press **Upload videos** to add video files of it (MP4/WEBM, one sign per video). Each video
   counts as one recording; the app also trains on four slightly changed copies of it (speed, zoom, position,
   light). Upload **5+ videos per sign**, ideally of different people: with only one or two, the model learns
   those videos but not the sign in general.
4. Press **Start training**. Training takes a few minutes. It starts from the current model, so signs that already
   work keep working, and your own recordings count at least three times (a new sign as often as a typical public one). The new model is used
   immediately. When it finishes, the page lists your newest videos with the model's top 3 guesses, so you can
   see whether your sign was learned. Then try it live on **Translate**.

Recordings are saved as hand-landmark coordinates (`backend/data/own/<kind>/`) for training. A small video of every
camera recording and upload is kept too (`backend/data/own/videos/`): the **Sign guide → Your signs** tab shows the
newest video of each sign you added, and the Record page shows how the trained model reads them. **Delete last**
removes a recording together with its video. None of this goes to git.

Because training starts from the current model, which has seen every video, the test accuracy a retrain reports is
optimistic. The numbers in the table above are the honest ones. To measure from scratch yourself:
`python -m scripts.train_dynamic --kind sentence --fresh` (or `train_static --fresh`, `train_dynamic --fresh`).

### Adding more public data

- **Letters:** `get_public_data.bat` re-downloads the original ISL images (~290 MB) and converts them again.
  Only needed if you change the feature extraction.
- **More words (INCLUDE dataset, AI4Bharat, CC-BY-4.0):** download more category zips from
  <https://zenodo.org/records/4010759> (e.g. `Pronouns_1of2.zip`, `Days_and_Time_1of3.zip`), unzip them into one
  folder, then in Anaconda Prompt:

  ```bat
  conda activate signvision
  cd backend
  python -m scripts.prepare_videos --src "D:\datasets\INCLUDE" --name include
  python -m scripts.train_dynamic
  ```

## 4. Command-line reference

Run these inside `backend/` after `conda activate signvision`.

| Command | Purpose |
|---|---|
| `python -m scripts.download_isl_images` | Download the public ISL alphabet images |
| `python -m scripts.prepare_images --src <folder> --name <name>` | Images (one sub-folder per sign) → landmarks |
| `python -m scripts.prepare_videos --src <folder> --name <name>` | Videos (one folder per word) → landmark clips |
| `python -m scripts.train_static` | Train the letters/numbers model (+ SVM, RF, k-NN, LogReg baselines) |
| `python -m scripts.train_dynamic` | Train the words model (GRU and LSTM, best one kept, + baselines) |
| `python -m scripts.train_dynamic --kind sentence` | Train the sentences model |
| `python -m scripts.prepare_videos --kind sentence --src <folder> --name <name>` | Sentence videos (one folder per sentence) → landmark clips |
| `python -m scripts.make_sign_clips` | Rebuild the Sign guide videos from the datasets |
| `python -m scripts.download_speech_model` | Download the offline speech-to-text model (done by setup) |
| `python -m scripts.evaluate_cross --kind static` | Cross-dataset test: train on public data, test on your recordings |

Add `--help` to any command for options (e.g. `--epochs`, `--no-public`, `--no-own`).
`train.bat` trains both models in one go. `dev.bat` starts hot-reloading servers for frontend development.

Every training run writes figures and numbers for the paper to `backend/reports/<static|dynamic>/`:
`confusion_matrix.png`, `training_curves.png`, `model_comparison.png`, `per_class_f1.png`,
`dataset_distribution.png`, `classification_report.txt` and `metrics.json`.

## 5. How it works

```
Browser (React)                         Backend (FastAPI, Python)
┌────────────────┐   JPEG frames    ┌──────────────────────────────────────────────┐
│ webcam capture │ ───────────────▶ │ OpenCV pre-processing (resize, low-light     │
│ skeleton view  │    WebSocket     │   CLAHE)                                     │
│ transcript     │ ◀─────────────── │ MediaPipe HandLandmarker → 2 × 21 3-D points │
│ speech output  │  sign + text     │ features: wrist-centred, scale-normalised    │
└────────────────┘                  │ Letters: MLP on one frame                    │
                                    │ Words:   Bi-GRU/LSTM + attention on 30 frames│
                                    │ smoothing + sentence builder, SQLite history │
                                    └──────────────────────────────────────────────┘
```

- **Features**: each hand is shifted so the wrist is at the origin and scaled to unit size, making recognition
  independent of distance and position; the hand-to-hand vector captures two-handed ISL signs. Words also use
  wrist positions over time.
- **Augmentation** during training: mirroring (left-handed signers), rotation, scaling, shifting, landmark noise,
  and for words time-warping and dropped frames.
- **Honest evaluation**: train/test splits keep whole recordings (and blocks of consecutive dataset images)
  on one side, so near-duplicate frames never leak into the test set.

## 6. Project structure

```
signvision/
├── setup.bat / run.bat / dev.bat / train.bat / get_public_data.bat   Windows one-click scripts
├── setup.sh / run.sh                                                 Linux/macOS equivalents
├── environment.yml                     Python 3.11 + Node.js 20 + all pinned libraries
├── backend/
│   ├── app/            FastAPI server: REST API, WebSockets, history DB, background training
│   ├── signvision/     ML package: hands.py, features.py, models.py, engine.py, data.py, trainer.py
│   ├── scripts/        dataset download/preparation and training scripts
│   ├── assets/         MediaPipe hand_landmarker.task model
│   ├── models/         trained models (static_model.pt, dynamic_model.pt)
│   ├── reports/        metrics and figures from training
│   └── data/           recordings, processed datasets, SQLite database (not in git)
├── frontend/           React + TypeScript + Tailwind web app (Vite)
└── docs/               IEEE paper and project report
```

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `conda` is not recognized / "Conda was not found" | Run `run.bat` from **Anaconda Prompt** (or a PowerShell where `conda` works). |
| `run.bat` is not recognized in PowerShell | Type `.\run.bat` (PowerShell needs the `.\`). |
| Camera doesn't start | Allow camera in the browser (camera icon in the address bar); close Zoom/Teams/Camera apps; use `http://localhost:8000`, not an IP address. |
| "Can't reach the SignVision server" | `run.bat` window must stay open. If port 8000 is busy, close the other program or restart the laptop. |
| Random words typed when nobody signs | Record "No sign (idle)" 15+ times in Words mode, then train the words model. |
| Letters are typed wrongly | Good light, plain background, hands fully in view; record your own samples and retrain. |
| Slow (< 8 fps) | Close other heavy apps; plug in the charger (power-saving mode slows the CPU). |
| `DLL load failed` when the server starts | Install the Microsoft Visual C++ Redistributable (x64): <https://aka.ms/vs/17/release/vc_redist.x64.exe>, then run `run.bat` again. |
| `run.bat` stops halfway | Check internet and run it again; it continues where it stopped. |

## 8. Technology (all open source)

Frontend: React 19, TypeScript, Vite, Tailwind CSS, lucide icons, Atkinson Hyperlegible Next font, Web Speech API.
Backend: Python 3.11, FastAPI, Uvicorn, WebSockets, SQLAlchemy + SQLite.
ML: MediaPipe Hand Landmarker (Apache-2.0), OpenCV, PyTorch, scikit-learn, NumPy, pandas, Matplotlib, seaborn.
Speech-to-text: faster-whisper (MIT) with the Whisper base.en model (MIT), running offline on the CPU.

## 9. Data sources and credits

- ISL alphabet images (35 classes): Kaggle "Indian Sign Language (ISL)" dataset, via the Hugging Face mirror
  `Hemg/Indian_sign_language_dataset`. Cite the original authors in the paper.
- INCLUDE: A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra, "INCLUDE: A Large Scale Dataset for Indian Sign
  Language Recognition", ACM Multimedia 2020. CC-BY-4.0.
- ISL-CSLTR: R. Elakkiya, B. Natarajan, "ISL-CSLTR: Indian Sign Language Dataset for Continuous Sign Language
  Translation and Recognition", Mendeley Data, V1, 2021, doi:10.17632/kcmpdxky7p.1. CC BY 4.0. Used for the
  sentence model and the Sign guide videos (shortened and resized).
- MediaPipe Hand Landmarker model, Google, Apache-2.0.
- Whisper (OpenAI, MIT) via faster-whisper (SYSTRAN, MIT).
- cloudflared (Cloudflare, Apache-2.0) for the room links; qrcode-generator (Kazuhiko Arase, MIT) for the QR code.
