# windclean

**Turn wind-wrecked GoPro motorcycle audio back into the sound of your bike.**

On a moving bike, your GoPro records mostly wind. windclean works out what your engine was doing from that windy
audio, then rebuilds the soundtrack from real, clean recordings of a bike. No AI-generated sound, no uploads: it runs
on your own computer, and your video quality is never touched.

## Watch it

Each video plays the same stretch of road several times, once per audio track, with a label on screen.
Turn the sound on.

### Triumph Scrambler 400 X: what windclean is built for

**Red-dirt trail, Kailasagiri** (36 s): GoPro mic → windclean → **the real clean mic** on the same ride, for comparison

https://github.com/user-attachments/assets/f952f5af-7ddc-42b3-ad39-e2fe199d7081

**Highway, Kinnaur** (24 s): GoPro mic → windclean

https://github.com/user-attachments/assets/f07bf25d-6d82-415d-a122-6ae42c9a0017

### Other bikes: add-ons

> [!NOTE]
> windclean was built and tuned for my Scrambler 400 X. The other bikes are add-ons, made from the few minutes of
> clean recordings I happened to have, so they bend and join more and won't sound as good. For the best result,
> [record your own bike](docs/GUIDE.md#make-it-sound-like-your-bike).

**Aprilia RS 457, Horsley Hills** (36 s): GoPro mic → windclean → the real clean mic (this stretch was kept out of
windclean's recordings)

[Watch](docs/demo/aprilia_rs457_horsley.mp4)

**Hero XPulse 210, broken tarmac, Kailasagiri** (36 s): GoPro mic → windclean → the real clean mic (this stretch was kept
out of windclean's recordings)

[Watch](docs/demo/xpulse210_kailasagiri.mp4)

**Hero XPulse 200, mountain hairpins, Anini** (24 s): GoPro mic → windclean (built from 1.5 minutes of windy phone memos)

[Watch](docs/demo/xpulse200_anini.mp4)

## What you need

- A Windows 10/11 PC or a Mac (Linux works too)
- 8 GB of RAM (16 GB for long videos) and about 2 GB of free space
- Internet for the one-time setup (about 1 GB download)

## Set it up (once)

1. Click the green **Code** button at the top of this page → **Download ZIP**. Unzip it somewhere you'll find again,
   like your Documents folder.
2. In the unzipped folder:
   - **Windows:** double-click **`Install (Windows).bat`**. If Windows says "Windows protected your PC", click
     **More info** → **Run anyway**.
   - **Mac:** right-click **`Install (Mac).command`** → **Open** → **Open**. (A plain double-click gets blocked the
     first time, because the file isn't from the App Store.)
   - **Linux:** run `./install-linux.sh` in a terminal.
3. Wait 5–15 minutes until it says **All set!**

## Use it

Drag your ride videos onto **`windclean.bat`** (Windows) or **`windclean.app`** (Mac). Or double-click it and pick the
videos. On Linux, run `./windclean.sh`.

It asks two questions: **which bike** (press Enter for the Scrambler) and **off-road or road** (type `y` for trail
footage, or press Enter for road). Then leave the window open; it takes about half the video's length.

Your results show up in a new **`windclean`** folder next to your videos:
- **`<name>_clean.mov`**: your video with the new sound. The picture is the original, bit for bit.
- **`<name>_clean.wav`**: just the new sound, for DaVinci Resolve, Premiere or CapCut.

## Good to know

- **Pick the bike it should sound like.** windclean was built for the Triumph Scrambler 400 X (35 minutes of
  recordings, plus trail). As add-ons it also comes with a Royal Enfield Himalayan 450, Aprilia RS 457, Hero XPulse 210
  and Hero XPulse 200, from only a few minutes each, so expect more audible joins. The launcher asks which one.
  **Recommended: bring your own bike.** Record a few minutes with a phone in your jacket: see
  [Make it sound like your bike](docs/GUIDE.md#make-it-sound-like-your-bike).
- **Road or off-road matters.** Trail riding is twitchy, bumpy and slow; highway riding is smooth and windy.
  windclean treats them differently, so pick the right one for each video.
- **GoPro footage works best**, because windclean also reads the GoPro's motion sensor to tell when the engine is off.
  Other cameras and phones work too.
- **It rebuilds, it doesn't recover.** You get a believable soundtrack that follows your revs, not the exact sound of
  that day.
- **Tested on Linux so far.** Windows and Mac should work. If something breaks,
  [open an issue](https://github.com/SidtehDuck/windclean/issues) with a screenshot of the error.

## More

- [The full guide](docs/GUIDE.md): system requirements, command-line use and all the options, your own bike's sound,
  syncing a separately recorded audio file (avsync), troubleshooting, and how it works.
- [How it got here, in pictures](docs/windclean_explained.pdf) (a 5-page PDF), and the
  [version history](docs/VERSIONS.md).
- Audio-only samples: [Scrambler highway](docs/demo/scrambler_2_windclean.mp3)
  ([GoPro](docs/demo/scrambler_1_gopro.mp3), [jacket mic](docs/demo/scrambler_3_jacket_mic.mp3)) and
  [Hero XPulse 200 hairpins](docs/demo/xpulse_2_windclean.mp3) ([GoPro](docs/demo/xpulse_1_gopro.mp3)), from an
  earlier version.

![GoPro vs windclean vs jacket mic](docs/demo/spectrogram.png)

*12 seconds of trail riding, seen as sound. The bright horizontal lines are the engine's harmonics: they rise and fall
with the revs. The GoPro buries them in noise. windclean rebuilds a clean stack that follows the real one, from
recordings it was never given for this ride.*

## License

MIT, see [LICENSE](LICENSE). The bank recordings and demo clips are the author's own rides, shared under the same
license.
