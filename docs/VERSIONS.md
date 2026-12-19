# windclean: how it got here (raw material for the website / docs)

Sid's verdicts are in quotes; the numbers come from the held-out evals in `runs/`.

## Before the numbered versions
- **Denoiser (U-Net)**: good on paper, but it sounded like muffled TV static.
- **DDSP synth**: the harmonics collapsed into shaped noise.
- **Granular (50 ms grains)**: right timbre, but about 8 source switches a second made it sound like a DJ scratching.

## The numbered versions
| | What changed | Outcome |
|---|---|---|
| v1 | **Long-run stitching**: play one real clean recording for 1-3 s, speeding it up or slowing it down like tape to follow the RPM | ~8 → ~1 switch/s, glitchiness gone |
| v2 | **Physics prior**: the RPM trace is smoothed into realistic ramps with rare kinks (L1 trend filter) | fixed the twitchy throttle; "insane progress" |
| v3 | **Realism pass**: match pull vs roll-off state, undo varispeed's resonance shift, quiet GoPro ambience layer, filter windy XPulse memos | Sid's pick at the time |
| v4 | Octave fix (half-pitch labels made the XPulse "redline") + anti-loop search | anti-loop pulled in duller audio: too muffled |
| v5 | Milder anti-loop | still dull |
| v6 | v3's planner + octave fix | brightness back, lighter loops; long-time favourite |
| v7 | + night pocket recordings | better lows, but the source was "submarine"-muffled; EQ helped, not enough |
| v8 | v6 + clean sections of new phone rides, tone-matched to the jacket mic; tracker v3; engine-off gate | slight edge over v6 |
| v9 | **Sid's riding style**: when the GoPro can't hear the engine, assume a smooth rider (confidence-weighted prior, steady sources); engine-off latch so shut-offs stay silent; rev ceiling against wind-buffet spikes | "more believable"; became the default |
| v10 | **Road vs off-road as explicit modes** (`--offroad`), terrain-aware bank, avsync | see below |

## v10: off-road (Kailasagiri, 4 Sep 2025)
The data: a 3 h 20 min phone memo in the jacket's back-protector sleeve, running through a whole day: Scrambler on
highway, XPulse 210 on broken tarmac, Scrambler on red-dirt trail, Scrambler back on highway. All 5 GoPro clips line
up to ~2 ms. It's the first off-road ride with a clean reference.

What it showed (leave-one-out, the clip under test kept out of every bank):
- On trail the GoPro hears the engine fine (slow, little wind): the tracker is **98-99 % within 100 cents** of the
  clean mic, a median of **20 rpm** off.
- Real trail throttle: **4-5 direction changes a second**; highway: ~0.8 (and v9 reproduces highway at 0.78).
- v9's smooth-rider prior flattened the trail to 0.5-0.7 a second, which is highway riding on a trail. Sid: "it
  mimics that highway vibe on offroad, which sounds extremely unnatural".
- So off-road is its own mode, not a blend ("both in one would result in something messy"):
  - a trail-only bank (Kailasagiri trail clips);
  - RPM straight from the tracker (only glitch removal and a 50 ms polish);
  - no smooth-rider / steady-source rules;
  - the GoPro's own world loud in the mix (impacts, gravel, suspension) with a little real wind kept for the
    feeling of movement.
- Road mode keeps v9 and also prefers sources from matching terrain (every bank frame carries its ride's
  roughness from the GoPro accelerometer). On a rough clip it suggests `--offroad`.

## Side tool: avsync
Recorded audio separately (phone, lav)? `bin/avsync AUDIO VIDEO... -o OUT [--mux]` writes one WAV per clip that
starts on the clip's first frame, with the same length and clock drift removed: drop it on the DaVinci timeline at
the clip start. 30 s clips find their spot in a 3-hour recording to within 0.1 ms.

## Data that made it possible
- Sunset jacket-mic ride (Scrambler 400 X, 3 clips): the reference tone.
- Dec 2026 phone rides (Scrambler on the 15T sprocket, Himalayan 450), GPS track: riding-style stats (shifts at
  ~4,800 rpm, 0.4 % of the time above 7k).
- Kailasagiri 2025: off-road.
- Spiti 2024 (Kaza-Manali, Kinnaur): real-world test footage without a clean reference.
