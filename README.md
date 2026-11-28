# Video Studio

A video maker that runs on your own computer, in your web browser. It has five tools:

| Tool | What it does |
|---|---|
| **Long video → Shorts** | Paste a YouTube link or upload a long video. It writes down every word spoken, finds the strongest moments, and cuts them into vertical 9:16 clips with word-by-word captions and a hook title, best clip first. |
| **Nursery rhyme** | Type an idea ("three little ducks splash in a puddle"). It writes an original rhyme with a refrain, composes a tune with ukulele, xylophone and claps, sings it, and animates toy-like characters dancing on the beat, with the lyrics on screen. |
| **Kids cartoon** | Type an idea ("a toddler and a blue hippo swing on jungle vines"). It makes a bright, gentle 3D-style cartoon in 3–5 camera shots, with playful music and sound effects. Unsuitable ideas are refused. |
| **Found footage** | Type an idea ("a delivery driver keeps coming back at 3 a.m."). It writes a short eerie story, narrates it, and shows it as doorbell-cam, security-cam or bodycam footage with a ticking timestamp and captions. |
| **Rain & ambient** | Pick rain on a window, thunderstorm, forest rain, fireplace, ocean or snow. It makes a calm, seamlessly looping video with its own sound, from 30 seconds up to 1 hour, for sleep and study channels. |

It is **free to use as it is**: everything works with no accounts or paid services. The pictures are drawn by
the app itself and the voice is a free offline voice (it sounds a little robotic).
If you later add keys for paid AI services (see "Optional AI upgrades"), the same buttons produce
AI-generated video, natural voices and smarter scripts.

> Only clip videos you own or have permission to use. You are responsible for what you post.

---

## Setup

### Option A: Docker (easiest, works the same on Mac, Windows and Linux)

1. Install **Docker Desktop**: https://www.docker.com/products/docker-desktop/ and start it.
2. Download this project (on GitHub: green **Code** button → **Download ZIP**, then unzip it).
3. Open a terminal in the project folder and run:

```bash
docker compose up --build
```

4. The first start takes a few minutes. When it says `Uvicorn running`, open **http://127.0.0.1:8000** in your browser.

To stop it, press `Ctrl+C` in the terminal. Your videos are kept in the `data` folder.

### Option B: Without Docker

You need **Python 3.11 or newer**, **FFmpeg** (the video engine) and **espeak-ng** (the free offline voice).

- **Mac** (with Homebrew, https://brew.sh):

```bash
brew install python ffmpeg espeak-ng
```

- **Ubuntu / Debian Linux**:

```bash
sudo apt install python3 python3-venv ffmpeg espeak-ng fonts-dejavu-core
```

- **Windows**: the easiest way is Option A (Docker), or run Option B inside WSL (Ubuntu) using the Linux line above.

Then, in the project folder:

```bash
./run.sh
```

The first run installs everything it needs (a few minutes). Then open **http://127.0.0.1:8000**.

The first time you make Shorts, the app downloads the free speech-to-text model (about 150 MB). This happens once.

---

## How to use it

1. Click a tool's tab at the top.
2. Fill in the form. Every field has a sensible default, so you can just type an idea and press **Make it**.
3. Your video appears under **Your videos** with a progress bar. When it says **done**, play it right there or
   click **Download**.

Typical times on a normal laptop: a 10-second cartoon about 15 seconds, a 30-second found-footage story about
40 seconds, a 1-hour rain video about 1 minute. Shorts from a long video take about as long as the video itself
(most of that is listening to the speech).

---

## Optional AI upgrades

Copy `.env.example` to a new file named `.env` and fill in only the keys you want. Then restart the app.
The top of the page shows which AI services are switched on. Anything without a key keeps using free mode.

| Key in `.env` | Service | What it improves |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude (https://console.anthropic.com) | Picks the best moments in long videos, writes the found-footage stories and the nursery rhyme lyrics. |
| `FAL_KEY` | fal.ai (https://fal.ai) | Real AI-generated video (Kling, Seedance and other models) for cartoons, rhymes, found footage and ambient scenes. Choose the model with `FAL_VIDEO_MODEL`. |
| `ELEVENLABS_API_KEY` | ElevenLabs (https://elevenlabs.io) | Natural, human-sounding narration. |

These services charge per use. Check their prices first. Keep `.env` private: never share it or upload it to GitHub
(it is already excluded by `.gitignore`).

---

## For developers

- Stack: Python, FastAPI, FFmpeg, faster-whisper (speech to text), yt-dlp (downloads), numpy and Pillow (drawing
  and sound), plain HTML/JS front end with no build step.
- Layout and coding rules: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Each tool is one file in `app/features/`;
  the web form is generated from that file's `PARAMS`, so adding a tool needs no front-end changes.
- Tests (they make real videos, about 5 minutes):

```bash
.venv/bin/python -m pytest -q tests/
```

- The app listens on `127.0.0.1` only (your own computer) and has no login. Do not expose it to the internet as is.

## Known limitations of free mode

- The free voice is robotic, and the singing in nursery rhymes is rough. An ElevenLabs key fixes narration.
- Cartoon characters come from a fixed cast (duck, hippo, bear, bunny, cat, dog, elephant, frog, pig, owl, toddler)
  and 11 settings; ideas outside them use the closest match. AI video (`FAL_KEY`) has no such limit.
- Found-footage figures are simple silhouettes.
- A 1-hour heavy-rain video is about 650 MB.
