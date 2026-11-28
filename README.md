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
Add an **OpenRouter** key (see "AI quality") and the same buttons make real AI video with natural sound, using the same
models Kixy uses, paid per video.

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

## AI quality (recommended): OpenRouter

Free mode draws everything itself, so it looks like simple 2D animation. For Kixy-level video, the app uses the same
AI video models Kixy uses (ByteDance Seedance, Google Veo, Alibaba Wan) through **OpenRouter**, paid per video from your
OpenRouter credits. The same key also lets Claude write the stories and lyrics and pick the best moments in long videos.

1. Go to https://openrouter.ai/keys → **Create key**. Tip: set a **credit limit** (for example $10) on the key.
2. In the project folder, copy `.env.example` to a new file named `.env` (Windows: copy and rename it in File Explorer;
   make sure it is not called `.env.txt`).
3. Open `.env` in Notepad and put your key after `OPENROUTER_API_KEY=` (no spaces, no quotes). Save.
4. Restart the app (`Ctrl+C`, then `docker compose up`). The top of the page now says AI services are on.

Every AI tool then has a **Quality** choice, and the estimated price appears under the form before you press **Make it**:

| Quality | Kids cartoon / nursery rhyme | Found footage | Rain & ambient (whole video, any length) |
|---|---|---|---|
| Free | drawn by the app, $0 | drawn by the app, $0 | drawn by the app, $0 |
| AI · Draft | Seedance 2.0 Mini 480p, ≈ $0.27 per 8 s | Wan 3.0 480p, ≈ $1.50 per 30 s | Seedance 2.0 Mini, ≈ $0.27 |
| AI · Good | Seedance 2.0 Fast 720p, ≈ $0.97 per 8 s | Seedance 2.0 Fast 720p, ≈ $3.60 per 30 s | Veo 3.1 Lite 720p, ≈ $0.40 |
| AI · Best | Seedance 2.5 720p, ≈ $1.85 per 8 s | Seedance 2.5 720p, ≈ $6.90 per 30 s | Seedance 2.0 720p, ≈ $1.20 |

Prices are estimates from OpenRouter's price list (November 2026); the real cost of each video is shown in its label.
Ambient videos make one AI clip and loop it seamlessly, so a 1-hour video costs the same as a short one.
Turning long videos into Shorts never uses video credits (it runs on your computer); with a key, Claude picks the moments
for a cent or two.

Keep `.env` private: never share it or upload it to GitHub (it is already excluded by `.gitignore`).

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
  and 11 settings; ideas outside them use the closest match. AI quality (OpenRouter) has no such limit.
- Found-footage figures are simple silhouettes.
- A 1-hour heavy-rain video is about 650 MB.
