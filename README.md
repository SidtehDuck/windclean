# windclean

**Turn wind-wrecked GoPro motorcycle audio back into the sound of your bike.**

Action cams on a moving motorcycle record mostly wind. The exhaust is in there somewhere, but buried.
Noise suppressors (RNNoise, DeepFilterNet, Adobe Enhance…) treat the engine as noise too and strip it out.

windclean takes the opposite approach. It works out **what your engine was doing** (RPM, throttle, engine on or
off) from the windy audio. Then it **rebuilds the soundtrack from real recordings of the bike**, made with a mic
that was out of the wind. No AI generates any audio: every sample you hear is a real exhaust recording, sped up or
slowed down like tape to follow your ride.

It runs on your own computer (Windows, macOS or Linux). Your video is never uploaded anywhere, and the picture is
never re-encoded: windclean copies the video stream bit for bit and only adds new audio.

## Watch it

Each video plays the same stretch of road several times, once per audio track, with a label on screen.
Click a video, then **View raw** (or the download button) to play it with sound.

| Video | What you hear |
|---|---|
| [Red-dirt trail, Kailasagiri](docs/demo/trail_kailasagiri.mp4) (36 s) | GoPro mic → windclean (off-road mode) → **the real clean mic** on the same ride, for reference. windclean never heard this clip. |
| [Highway, Kinnaur](docs/demo/highway_kinnaur.mp4) (24 s, vertical) | GoPro mic → windclean |
| [Broken road, Kaza to Manali](docs/demo/offroad_spiti.mp4) (24 s, vertical) | GoPro mic → windclean (off-road mode) |

All three are a Triumph Scrambler 400 X. Audio-only clips: [Scrambler highway](docs/demo/scrambler_2_windclean.mp3)
([GoPro](docs/demo/scrambler_1_gopro.mp3), [jacket mic](docs/demo/scrambler_3_jacket_mic.mp3)) and
[Hero XPulse 200 hairpins](docs/demo/xpulse_2_windclean.mp3) ([GoPro](docs/demo/xpulse_1_gopro.mp3)), both from an
earlier version (v6).

![GoPro vs windclean vs jacket mic](docs/demo/spectrogram.png)

*Top: the GoPro (wind). Middle: windclean. Bottom: a mic inside the rider's jacket on the same ride. The curved lines
are the engine's harmonics: windclean follows the real ride.*

**How it got here, in pictures:** [docs/windclean_explained.pdf](docs/windclean_explained.pdf) (5 pages, v1 → v10).

## Is this for you?

- **Footage:** GoPro works best, because windclean also reads the GoPro's motion sensor to tell when the engine is
  off. Any other camera or phone video works too; it then relies on the audio alone.
- **Your bike's sound:** out of the box, the output sounds like a **Triumph Scrambler 400 X** (single cylinder),
  because that's what the included recordings are. Other singles come out believable; a twin or an inline-four
  won't sound like itself. To get *your* bike, record a few minutes of it with a clean mic and build your own bank
  ([below](#make-it-sound-like-your-bike)).
- **Not a recovery:** it rebuilds a believable soundtrack that follows your RPM. It can't bring back sounds the wind
  fully hid (a specific horn, a mate shouting).

## System requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10, macOS 12, or Linux (64-bit) | Windows 11, macOS 14 on Apple Silicon |
| Python | 3.10 | 3.12 (tested) |
| RAM | 8 GB (clips up to ~10 min) | 16 GB (full 12-minute GoPro chapters) |
| Disk | 2 GB free (Python packages + windclean) | plus room for your output files |
| GPU | not needed | an NVIDIA GPU makes the RPM tracking faster |
| Other | [ffmpeg](https://ffmpeg.org) | |

**Speed** (Intel Core i7-8750H laptop, CPU only): a 75-second clip takes about 30 seconds, and a 10.8-minute clip
about 5 minutes (peak RAM 5.3 GB). Long clips need the most RAM, so on an 8 GB machine, cut very long recordings
into parts.

**Tested on Linux.** Windows and macOS use the same Python code and should work, but haven't been tested yet. If
something breaks, please open an issue with the error message.

## Install (once)

You type these commands into a terminal: **PowerShell** on Windows (Start menu → "PowerShell"), **Terminal** on
macOS (Spotlight → "Terminal").

### 1. Install Python 3.12

- **Windows:** download it from [python.org/downloads](https://www.python.org/downloads/). In the installer, **tick
  "Add python.exe to PATH"** before clicking Install.
- **macOS:** download it from [python.org/downloads](https://www.python.org/downloads/) and run the installer. (Or,
  with Homebrew: `brew install python@3.12`.)
- **Linux:** use your package manager (for example `sudo apt install python3.12 python3.12-venv`).

Check it: open a new terminal and run `python --version` (Windows) or `python3 --version` (macOS/Linux).

### 2. Install ffmpeg

windclean uses ffmpeg to read and write video.

- **Windows:** `winget install Gyan.FFmpeg`, then **close and reopen PowerShell**.
- **macOS:** install [Homebrew](https://brew.sh), then `brew install ffmpeg`.
- **Linux:** `sudo apt install ffmpeg` (or your distro's equivalent).

Check it: `ffmpeg -version` prints a version number.

### 3. Download windclean

Either click the green **Code** button on this page → **Download ZIP** and unzip it somewhere (for example
`Documents\windclean`), or with git: `git clone https://github.com/SidtehDuck/windclean`.

Then go into that folder in the terminal, for example:

```
cd Documents\windclean        # Windows
cd ~/Documents/windclean      # macOS / Linux
```

### 4. Install windclean into its own Python environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```
If PowerShell says *"running scripts is disabled on this system"*, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and try the second line again.

**macOS / Linux:**
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

This downloads PyTorch and a few other packages (about 1 GB on Windows and macOS). On Linux without an NVIDIA GPU,
run `pip install torch --index-url https://download.pytorch.org/whl/cpu` before `pip install -e .`, or pip downloads
the 3 GB GPU version.

**NVIDIA GPU (optional, Windows/Linux):** install the CUDA build of PyTorch from
[pytorch.org/get-started](https://pytorch.org/get-started/locally/) (pick *Pip* and your CUDA version) after the
steps above. windclean uses the GPU automatically when it can, and falls back to the CPU when it can't.

## Use

Every time you open a new terminal, go to the windclean folder and activate the environment first:
`.venv\Scripts\Activate.ps1` (Windows) or `source .venv/bin/activate` (macOS/Linux).

```sh
# one video: writes out/GX010455_clean.wav and, with --mux, out/GX010455_clean.mov
windclean GX010455.MP4 -o out --mux

# a whole folder of videos
windclean "D:\GoPro\Ride to Kaza" -o out --mux

# trail footage: use off-road mode
windclean GX010352.MP4 -o out --offroad --mux
```

Put paths with spaces in quotes. On Windows you can drag a file from Explorer into PowerShell to paste its path.

**What you get, per video:**
- `<name>_clean.wav`: the new audio (48 kHz, 24-bit). Drop it into any editor and line it up with the clip's start.
- With `--mux`, `<name>_clean.mov`: your original video (copied, not re-encoded) with the windclean audio as track 1
  and the original camera audio as track 2. It plays in VLC, QuickTime and phones, and imports into DaVinci Resolve or
  Premiere with both tracks.

**Options:**

| Option | What it does |
|---|---|
| `--offroad` | Trail mode (see below). Use one mode per video. |
| `--mix 0.2` | Blend 20 % of the original camera audio back in. |
| `--ambience -9` | How loud the camera's own world (traffic, gravel, wind-cut) sits under the exhaust, in dB. Default −12 on road, −6 off-road. |
| `--bank NAME` | Which bike's recordings to rebuild from (default `scrambler400x`). |
| `--cpu` | Don't use the GPU. |

### Road or off-road?

Off-road is a different sound. The throttle is twitchy by nature, there are impacts and airborne tyres, and you're
slow, so there's little wind. The road rules (assume a smooth rider, prefer steady recordings, cut the wind hard)
make a trail sound like a highway, so `--offroad` drops them:
- RPM comes straight from what the camera hears (on a trail it hears the engine well: 98-99 % of the time within a
  semitone of the clean mic);
- the exhaust is rebuilt from trail recordings only;
- the camera's own world (gravel, suspension, impacts) sits louder in the mix, with a little real wind kept for the
  feeling of movement.

If a road-mode clip reads as mostly rough (from the GoPro's motion sensor), windclean prints a hint to re-run it with
`--offroad`.

## Make it sound like your bike

You need a **bank**: a few minutes (more is better) of your bike recorded with a mic that's out of the wind, ridden
normally: idle, pull-aways, cruising, roll-offs, shifts. It doesn't need to match any video.

What works:
- a phone recording a voice memo **inside your jacket**: the back-protector pocket, or between rider and pillion;
- a lav mic or small recorder under a furry windscreen ("deadcat");
- a recorder strapped near the exhaust, out of the airflow.

What doesn't: a phone in an outer pocket or a tank bag in the wind. Listen back before you build: if you hear wind
roar, it's too windy.

```sh
windclean --build-bank mybike memo1.m4a memo2.m4a
windclean GX010455.MP4 -o out --bank mybike --mux
```

`--build-bank` labels the recordings once (engine pitch every 10 ms) and saves them to `models/banks/mybike/`. It
prints how many minutes are usable. Aim for 10+ minutes: a short or windy bank means more bending and more joins.

## Sync a separately recorded audio file (avsync)

Recorded audio on a phone or recorder and video on the camera? avsync finds where each clip sits in the long
recording, removes the drift between the two clocks, and writes one WAV per clip that starts on the clip's first
frame. In your editor, drop it at the clip's start.

```sh
avsync phone_memo.m4a GX010348.MP4 GX010351.MP4 -o synced
avsync phone_memo.m4a GX010348.MP4 -o synced --mux     # also write .mov files with the synced audio
```

Clips need about 20 seconds or more of sound both devices heard (engine, voices, a couple of claps). Shorter ones
are flagged LOW CONFIDENCE. In tests, 30-second clips found their place in a 3-hour recording to within 0.1 ms.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` / `python3` not found | Reinstall Python and tick "Add python.exe to PATH" (Windows). Open a new terminal. |
| `ffmpeg` not found | Install ffmpeg (step 2), then close and reopen the terminal. |
| `windclean` not found | Activate the environment first (see **Use**). |
| "running scripts is disabled" (Windows) | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Out of memory / the computer freezes | Close other apps, or cut the video into shorter parts. |
| "GPU unavailable, using CPU" | Something else is using the GPU. That's fine; it just takes longer. |
| It sounds like a different bike | It is: the default bank is a Scrambler 400 X. Build your own bank. |
| Too many audible joins | Your bank is short or windy. Record more clean riding. |

## How it works

```
video ──► audio ──► RPM tracker ──► physics prior ──► run planner ──► varispeed stitch ──► + ambience ──► clean.wav / .mov
      └──► motion sensor (GPMF) ──► engine on/off gate ──────────────────────────────────────────────┘
```

1. **RPM tracking through wind** (`windclean/tracker.py`, `windclean/pitch.py`). A small neural network (2 M
   parameters) reads the camera's spectrum and predicts the engine's firing frequency every 10 ms. It was trained on
   GoPro audio paired with a clean jacket mic, which supplied the answers. Where the engine is clearly audible (idle,
   slow riding) a classic harmonic tracker takes over.
2. **Physics prior** (`windclean/physics.py`). Road speed changes slowly, so within a gear RPM moves in smooth ramps;
   shifts and blips are rare, fast events. A trend filter turns the tracker's jittery estimate into a believable
   throttle trace. Where the camera can't hear the engine at all, it assumes a smooth rider.
3. **Engine on/off gate** (`windclean/gate.py`). The engine is "on" when the GoPro's motion sensor shows riding
   vibration, idle harmonics are audible, or there's engine rumble in the low end. When the engine is off, the
   rebuilt exhaust fades out and only the real ambience plays.
4. **Long-run varispeed stitching** (`windclean/stitch.py`). It **rides one real recording for 1-3 s at a time**,
   reading it faster or slower like tape so its pitch follows your RPM, and switches only when the bend would exceed
   ±19 % or the throttle state no longer fits. The next stretch is chosen by simulating ~64 candidates ahead and
   keeping the one that fits longest with the least bending. Joins are 250 ms crossfades, aligned to the engine's
   firing cycle and level-matched.
5. **Ambience** (`windclean/ambience.py`). The camera also heard the world: traffic, horns, the road. That layer is
   EQ'd to sound like the reference mic, limited to 250 Hz-5 kHz, ducked during gusts, and mixed in quietly.

### Results

On rides windclean never heard (the clip under test was kept out of the bank):

| | earlier approach (50 ms grains) | windclean | real jacket mic |
|---|---|---|---|
| source switches per second | ~8 | 0.15-0.7 (v10) | – |
| pitch within 100 cents of the real ride | 62-98 % | 85-98 % (v6-v10) | – |

On rough trail (Kailasagiri), how often the throttle changes direction:

| | v9 (road rules) | v10 `--offroad` | real jacket mic |
|---|---|---|---|
| direction changes per second | 1.2-1.5 | 4.4-4.6 | 4.0-5.1 |

The full story, version by version: [docs/VERSIONS.md](docs/VERSIONS.md), or in pictures:
[docs/windclean_explained.pdf](docs/windclean_explained.pdf).

## Limits (honest ones)

- **It sounds like the bike in the bank.** Use your own bank for your own bike.
- **The bank is everything.** A few minutes of clean, varied riding beats any tuning.
- **It reconstructs; it doesn't recover.** You get a believable performance that tracks your RPM, not a recording.
  For professional work, a mic with a deadcat still wins.
- Tested on single-cylinder and parallel-twin engines (Scrambler 400 X, RS 457, XPulse 200/210, Himalayan 450) and
  GoPro HERO footage. The tracker was trained on those rides.

## What didn't work (so you don't have to try it)

- **Mask/residual U-Net denoiser** (`windclean/model.py`): scored well on spectral losses, but it sounded like
  muffled TV static. The engine harmonics sit below the wind, so a regression model learns the average: an
  exhaust-coloured noise band.
- **DDSP harmonic + noise synth** (`windclean/synth.py`): the harmonics collapsed; the loss rewarded shaped noise
  over exact harmonics.
- **50 ms granular synthesis** (`windclean/granular.py`): right timbre, but ~8 source switches a second sounded like
  a DJ scratching. It led to the long-run approach.

## Layout

```
windclean/             the library and CLI: cli, banks, tracker, pitch, physics, gate, stitch, ambience, ...
tools/                 research scripts: source sync (GCC-PHAT + drift fit), pair building, GoPro IMU parser,
                       avsync, bank export, evals and calibrations
models/tracker.pt      RPM tracker weights;  models/match_eq.npy  ambience EQ
models/banks/          scrambler400x (road) and scrambler400x_offroad (trail): 35 + 11 min of clean exhaust
docs/                  demo clips, the explainer PDF, the version history
```

Training the tracker yourself needs paired data (the same ride recorded by the camera and a clean mic):
`tools/sync_sources.py` → `tools/build_pairs.py` → `windclean/tracker.py`.

## License

MIT, see [LICENSE](LICENSE). The bank recordings and demo clips are the author's own rides, shared under the same
license.
