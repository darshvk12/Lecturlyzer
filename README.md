# Lecturyzer

Turn a lecture recording into notes, flashcards, a quiz and answers, where everything plays back the moment it came from.

Speech recognition and analysis run on the machine that runs Lecturyzer. No API key, GPU or FFmpeg install is needed.

To put a small public copy online for free, see [DEPLOY.md](DEPLOY.md).

## What's in it

**The website**: home, features, how it works, who it's for, a live demo that needs no account, help, contact, about, privacy, terms, and pages to sign up, log in and recover an account.

**The app**
- **Desk**: cards ready to review, what's coming up, and where you left off.
- **Library and courses**: sort, filter and group lectures.
- **Add a lecture**: a file up to 500 MB and 6 hours (MP3, M4A, WAV, FLAC, OGG, AAC, WebM, or the audio of MP4, MOV and MKV), or record in the browser. The transcript appears live, and work resumes if the app is closed midway.
- **The lecture hall**: every lecture plays in a 3D lecture hall. Press play and the lecturer's words are chalked on the board in time with the voice, key terms are underlined, and each chapter slides up a clean board in its own colour. Lectures you are forgetting look half wiped; reviewing their cards writes them back. Without WebGL the same board is shown flat.
- **Notes, transcript, quiz and questions** for each lecture. Press any line to hear it. Answers name their sources, and it says so when the lecture doesn't cover something.
- **Corrections**: fix a misheard sentence in place, then rebuild the notes from it.
- **My notes**: pin a thought to any second.
- **Review**: flashcards from every lecture, returning after 1, 3, 7, 16, 35 and 90 days as you keep getting them right.
- **Search** every lecture by meaning as well as by word.
- **Planner**: set an exam date and get three passes over each lecture, with export to your calendar.
- **Export** notes (Markdown or PDF), transcript, captions (SRT), flashcards (CSV for Anki), or the whole library as a zip.

## Run it

Needs Python 3.11 or newer.

```
git clone https://github.com/darshvk12/Lecturlyzer.git
cd Lecturlyzer
python -m venv .venv
.venv\Scripts\activate          # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000, create an account and try the sample lecture. The account lives in a database on your machine. If you used Lecturyzer before it had accounts, the first account you create takes over your existing lectures. The first lecture downloads the speech and search models (about 750 MB in total); after that it works offline.

## Optional settings

Copy `.env.example` to `.env`.

| Setting | What it adds |
| --- | --- |
| `ASR_MODEL`, `ASR_LANGUAGE` | Whisper, for Hindi and other languages the default model doesn't cover. Slower, with approximate word timing. |
| `LLM_MODEL` with `OPENAI_API_KEY` or `LLM_BASE_URL` | Notes and answers written by a language model, from any OpenAI-compatible endpoint including a local Ollama. **Transcript text is sent to that endpoint.** Every point must cite a real line of the transcript or it is dropped. |
| `YOUTUBE_API_KEY` | Actual videos in Further reading, instead of search links. |
| `SECRET_KEY` | Signs the login cookie. Without one, a random key is made and kept in the data folder. |
| `HTTPS` | Set to `1` behind HTTPS so the login cookie is never sent unencrypted. |
| `HOST`, `PORT`, `DATA_DIR` | Where it runs and where lectures are kept. If you change `HOST`, anyone who can reach the address can create an account, so put it behind HTTPS. |

## Keyboard

Space plays and pauses, left and right skip 5 seconds, `F` goes full screen, `/` jumps to the question box, and on a flipped flashcard `1` is missed and `2` is knew it.

## Good to know

- Speech recognition mishears things, names especially. That is why every line can be played.
- Without a language model, notes are selected sentences rather than rewritten ones, and answers are quotes.
- Chapters, key terms and quizzes are tuned for English. Other languages transcribe, but their notes will be rougher.

## How it's built

```
app.py                       App setup, sign-in checks, security headers
routes/pages.py              The public website
routes/account.py            Sign up, log in, recovery, settings
routes/lectures.py           Lectures, courses, review, search, planner
utils/pipeline.py            Background worker: upload to notes, resumable; corrections
utils/transcription.py       Decoding (PyAV), speech recognition (ONNX Runtime), spectrogram
utils/text.py                Sentences with timing, sentence vectors
utils/summarizer.py          Chapters, key points, terms, flashcards, quiz
utils/question_answer.py     Answers with sources, search across lectures
utils/planner.py             Study plan and calendar file
utils/exports.py             Notes, transcript, captions and flashcards as files
utils/youtube_recommend.py   Further reading
utils/llm.py                 Optional language model
utils/store.py               SQLite storage
static/js/chalk.js           The chalk: handwriting strokes, boards and lecture covers
static/js/hall.js            The lecture hall (three.js)
static/js/script.js          What goes on the board, and when
static/js/sound.js           The sound strip on the timeline
static/js/player.js          The lecture player
static/js/icons.js           Lucide icons used by the app
static/js/study.js, app.js   The study page and the other app screens
static/js/site.js            The public site
tests/                       python -m pytest
```

## Credits

Font: Instrument Sans, SIL Open Font License. Icons: Lucide, ISC License. Both licences are in `static/fonts`. 3D: three.js, MIT License (`static/js/THREE-LICENSE.txt`). The chalk handwriting, the wood and the slate were made for this project. The sample lecture was written for this project and read by a synthetic voice trained on the public-domain LJ Speech dataset. Speech model: NVIDIA Parakeet TDT 0.6B v3 (CC BY 4.0).

## License

MIT.

## Author

Darsh, darshvk12@gmail.com. Contributions are welcome: fork, branch, and open a pull request.
