# Drosophila Music Lab: Technical Assessment, Architecture and Roadmap

Version 0.1 (2026-12-03). This is the first deliverable: the assessment comes before any code.

**Evidence labels used throughout**

| Label | Meaning |
|---|---|
| **[F]** | Published fact. Verified against the cited source during this assessment. |
| **[D]** | Dataset-derived. Inherits the dataset's own error rates; it is a machine-learning prediction or a reconstruction, not a direct measurement. |
| **[A]** | Modelling assumption, made by us or by the model we reuse. It must be listed in every run manifest. |
| **[U]** | Believed true from the literature but **not re-verified in this pass**. It must be checked before anything depends on it. |

---

## 0. Verdict in one page

1. **Feasible:** reproduce the published whole-brain fly model and drive it with sound through Johnston's organ (JO) neurons. The connectivity data is open (CC BY 4.0), the model code is open (MIT), and the model already includes, and was tested on, JO neurons.
2. **Feasible with work:** a GPU backend fast enough for the controlled experiments you describe. The published CPU model is far too slow for 60-second trials repeated across many stimuli (§4).
3. **The ear question, now settled:** a biologically faithful antenna would hear only the sub-kHz envelope and low frequencies of music (§2.1). **Per your decision (2026-12-03), the default ear is therefore a full-band artificial ear**: 20 Hz–20 kHz, mapped tonotopically onto the real JON input neurons (§3.2b). The central brain is real connectome; **the ear is a declared invention [A]**, like a cochlear implant fitted to a fly. The biological antenna stays available as a control, and comparing the two ears becomes an experiment in its own right.
4. **A hard limit to accept from the start:** the network cannot contain more information about the stimulus than its sensory input carries (data-processing inequality). "Can the network distinguish classical from metal?" is therefore bounded by "can the JO input spikes distinguish them?" The scientifically interesting question is *how the representation is transformed*: what is kept, where, with what latency and synchrony. It is not *whether* distinction is possible. Every analysis below therefore compares the network against its own input layer.
5. **Several requested features would undermine validity if enabled by default:** STDP everywhere, random background noise, and per-synapse random delays. Each one moves the model away from the version that was experimentally validated. They are planned as explicit, labelled extensions, never as defaults (§5.3).

---

## 1. Assumptions in the brief that I challenge

| Brief says | Problem | What I propose |
|---|---|---|
| Compare classical vs electronic with repeated trials | The model is deterministic given its input. Repeated trials of the *same track* only measure the noise *we* inject. For genre-level claims, the unit of replication is the **track excerpt**, not the trial. | Use several excerpts per category. Run trials within each excerpt to measure reliability. Run statistics at the excerpt level (§6). |
| Control for loudness | LUFS (human loudness) is irrelevant to a fly. What matters is energy in the antenna's band. | Normalise RMS *after* the antennal band-pass filter, in model input units (§3.3). |
| STDP | There is no established evidence for generic STDP across the fly central brain. The best-characterised fly plasticity is dopamine-gated, at mushroom-body KC→MBON synapses [U]. | Make STDP an opt-in "hypothetical" mode. A biologically motivated alternative is dopamine-gated plasticity restricted to the mushroom body (stage 6). |
| Synaptic delays | The published model uses one uniform delay (1.8 ms) [F]. Per-connection delays are not in the data. | Keep uniform delays by default. Distance-based delays derived from morphology are a labelled [A] option. |
| Real-time observation | Recording the membrane potential of every neuron at 0.1 ms for 60 s of a 139k-neuron brain is about 330 GB. Live 3D rendering of every spike is limited by the browser, not by the simulation. | **Simulate to disk, then replay in sync with the audio.** For analysis this is scientifically equivalent. A true live mode is offered only at the small scale (§7). |
| Full connectome too big for 6 GB | Memory is *not* the problem: all v783 connections fit in a few hundred MB (§4). **Simulation time** is the problem. | Benchmark every scale; the GPU backend is the critical path. |
| Inhibitory/excitatory connections are "biologically meaningful" | The sign comes from neurotransmitter **predictions** made from EM images (87% correct per synapse, 94% per neuron [F/D]). Glutamate is assumed inhibitory [A]. That holds via GluCl at many central synapses, but not universally. | Signs are tagged [D]/[A]. An experiment can swap the sign of glutamate to test sensitivity. |
| Use the hemibrain | The hemibrain covers part of one hemisphere. Whether it fully contains the auditory pathway (AMMC, JO afferents) was not confirmed in this pass [U]. | Use **FlyWire v783** as the primary dataset. Keep the hemibrain only for cross-checks. |

---

## 2. Biological datasets

### 2.1 The fly auditory system and the music mismatch

- **Johnston's organ** sits in the second antennal segment and holds about 480–500 sensory neurons (JONs) [F: Hampel et al. eLife 2020; Patella & Wilson 2018]. Their axons project to the **AMMC** in zones A–E (A–F after Hampel et al. renamed aJO to JO-F) [F].
- **Functional subgroups:** JO-A and JO-B respond to vibration (sound), while JO-C and JO-E respond to static deflection (gravity, wind) [F: Kamikouchi et al. 2009, quoted through secondary sources; primary text to re-read].
- **Tuning maps:** rough tonotopic maps exist in JON axons, the AMMC and the wedge (WED). The AMMC map is unilateral, the WED map bilateral [F: Patella & Wilson, Curr Biol 2018].
- **Auditory activity is widespread across the central brain,** and is mostly tuned to features of courtship song [F: Pacheco et al., Nat Neurosci 2021]. More than 20 auditory cell types organise song-feature detection [F: Baker et al., Curr Biol 2022]. **These two papers give us validation targets.**
- **The antenna is a particle-velocity (near-field) receiver, not a pressure receiver.** Its sensitivity is concentrated well below about 1 kHz and it is actively amplified, so its tuning depends on level [U: Bennet-Clark 1971; Göpfert & Robert 2002/2003; Nadrowski et al. 2008. The exact best frequency and cutoff were not confirmed in this pass and remain free parameters until then].
- **The natural stimulus is courtship song:** pulses with an inter-pulse interval of about 30–45 ms (typically ~35 ms) and carriers of about 200–450 Hz, plus sine song at about 120–180 Hz [F, with ranges varying by source].

**Consequences for music (must appear in the UI and in every report):**

- Melodies, harmonics and timbre above roughly 1 kHz are largely invisible to this sensor.
- Pitch differences between notes above about 500 Hz will not map onto distinct JON tuning.
- The surviving information is low-frequency energy (bass, kick drums), the amplitude envelope (rhythm, onsets) and slow spectral changes.
- A speaker in a room produces particle velocity at the fly that depends on distance and geometry. We bypass the acoustics and define the stimulus *at the antenna*. That choice is an [A] decision.
- "Genre" differences will be confounded with production choices such as bass level, compression and dynamic range. Surrogate controls (§6) are what let us separate these effects.

### 2.2 Connectomes

| Dataset | Scope | Status for us |
|---|---|---|
| **FlyWire FAFB v783** (Dorkenwald et al. Nature 2024) | Whole adult female brain: 139,255 neurons [F]; about 54.5M synapses between them; 2.7M connections of ≥5 synapses [F]. No electrical synapses ("awaits a future EM dataset") [F]. | **Primary dataset.** Zenodo 10.5281/zenodo.10676866, CC BY 4.0, open access [F]. `proofread_connections_783.feather` is 852 MB [F]. |
| FlyWire annotations (Schlegel et al. 2024; `flyconnectome/flywire_annotations`) | Cell types and classes, side, neuropil. The v3.1.0 release "complete[ly] retyp[ed]" the JO neurons [F]. | Used for selecting JONs and auditory neurons. Per-subtype JON counts in v783: [U], to compute at stage 0. |
| Neurotransmitter predictions (Eckstein et al. Cell 2024) | Six transmitters; 87% correct per synapse, 94% per neuron [F]. | Sign assignment [D]. |
| Hemibrain (Scheffer et al. 2020) | Partial central brain, one hemisphere. | Cross-validation only. |
| **BANC** (Bates et al. Nature 2026) | Brain plus nerve cord, roughly 160–188k neurons (sources disagree) [F/conflicting], CC BY 4.0. | Later stage: lets us close the loop down to motor neurons. |

**Missing pieces of biology to state explicitly:**

- No gap junctions. JO-A/B neurons are known to couple electrically to the giant-fibre pathway [U], so that route is absent from the model.
- No neuromodulator or neuropeptide dynamics.
- No dendritic compartments.
- One set of LIF parameters for every neuron.
- Synapse count is used as a proxy for synaptic strength [A].
- The brain is female only. Male-specific auditory circuits, such as song-response neurons, are not represented.

---

## 3. Reusable models

### 3.1 Central network: Shiu et al., Nature 2024. Reuse it, do not reinvent it.

- **LIF parameters** [F, from the paper's Methods and `model.py`]:
  - V_rest = V_reset = −52 mV; V_th = −45 mV
  - τ_m = 20 ms; τ_syn = 5 ms (exponential decay)
  - refractory period = 2.2 ms; delay = 1.8 ms
  - W_syn = 0.275 mV per synapse, the model's single free parameter
- **Integration step:** dt is not set in `model.py`, so Brian2's default of 0.1 ms applies [U]. Confirm at stage 1.
- **Weights:** synapse count × ±1 × W_syn. A neuron is inhibitory when more than half of its presynaptic sites are predicted GABA or Glu [F].
- **Inputs:** Poisson trains at 10–260 Hz delivered to chosen sensory neurons [F].
- **Scale:** the paper used FlyWire v630 (127,400 neurons). The repository also ships `Completeness_783.csv` and `Connectivity_783.parquet` [F].
- **Directly relevant validation:** activating 147 JONs of classes JO-C/E/F/m predicted antennal grooming. JO-CE neurons drive aBN1, while JO-F neurons do not, despite synapsing directly onto it [F]. **This is our stage-1 acceptance test**, run on the very neurons we will stimulate.
- **Cost:** "≈5 min per 1,000 ms trial per CPU thread" [F]. The code is Brian2 only; no GPU version was found [F].
- **No spontaneous activity:** the model has no background noise, so without input it stays essentially silent [A, inherited from the model].

### 3.2 Sensory front end

- **Antennal mechanics:** a driven damped harmonic oscillator (v1), then the transducer-based active model of Nadrowski et al. 2008 (v2) [U, parameters to extract from the paper].
- **JON encoding:** subgroup-specific band-pass filtering, rectification and adaptation, producing spikes. The tuning targets come from Patella & Wilson 2018 and Azevedo & Wilson 2017 [U].
- **Benchmarks for the auditory pathway:** the song-feature models of the Murthy and Clemens labs (linear-nonlinear and dynamical-systems models [F: Baker 2022]). These are *validation references*, not components of the network.

### 3.2b Default ear: full-band tonotopic artificial ear (`fullband_tonotopic`)

The goal is for the listening brain to receive the **whole** signal, not a fly-adapted mix.

- **Signal analysis.**
  - A gammatone or ERB-spaced filter bank, 20 Hz–20 kHz, with about 64–128 channels.
  - In each channel: envelope extraction, compression and adaptation. This converts sound to firing rates, the way cochlear implants do.
  - Neurons cannot phase-lock to kHz frequencies, so fine structure above a few hundred Hz is carried *by which channel is active* (place code), not by spike timing. Low channels can still phase-lock.
- **Mapping onto real neurons.**
  - The channels are ordered from low to high and mapped onto the **vibration-sensitive JONs (JO-A, JO-B, JO-D)**, following their known rough tonotopy [F: Patella & Wilson 2018]: low channels go to JO-B-like neurons, high channels to JO-A-like neurons.
  - The channel-to-neuron assignment within a subtype is fixed by a seed and stored in the manifest.
  - The 20 Hz–20 kHz range is thereby *compressed* onto the fly's tonotopic axis. Nothing is filtered out.
- **Why not every JON.**
  - JO-C/E feed gravity, wind and grooming circuits [F: Kamikouchi 2009; Shiu 2024, antennal grooming].
  - Sending treble into them would drive grooming commands with cymbals.
  - By default they receive **nothing**. Sound does not produce the static antennal deflection they encode. Driving them is a possible option, labelled [A].
- **Stereo.** By default, left channel → left antenna JONs and right channel → right antenna JONs. This uses the bilateral wedge map [F: Patella & Wilson] and keeps stereo information instead of discarding it.
- **Level calibration.** The overall level is set so that channel rates fall within the 10–260 Hz range the published model was validated with [F: Shiu 2024]. That keeps the central network in its tested regime even with an invented ear.
- **What this changes scientifically.**
  - Ranking and decoding can now depend on melody, harmony and timbre, because the input carries them.
  - The question becomes "**how does a real fly central brain transform a human-like spectral decomposition of music?**"
  - Every figure carries the label "artificial ear". The bound from §0.4 still holds: the network cannot know more than this ear sends it.

### 3.3 Alternatives considered and rejected for now

- **FlyBrainLab/Neurokernel:** a heavy stack, and less directly tied to a validated whole-brain result.
- **Connectome-constrained trained networks** (Lappalainen et al. 2024, visual system): they require task training, which would inject the very "learned music features" the brief excludes.

---

## 4. Feasibility on your hardware (RTX 3060 6 GB, i7-12th gen, 16 GB RAM)

**Memory** (my estimate, to confirm at stage 3):

- 2.7M connections of ≥5 synapses (the Codex table lists 3.7M) × (int32 index + float32 weight) ≈ **30 MB**.
- Even the full per-neuropil edge file, about 17M rows, fits in about 200 MB in CSR form.
- Neuron state for 139k neurons is negligible.
- **The whole brain therefore fits in 6 GB of VRAM with a wide margin.**
- RAM peaks during Brian2 network *construction*: expect several GB. 16 GB is tight but workable.

**Time** (the real constraint):

- Published CPU cost: about 5 min per simulated second per thread.
- A 60 s trial is therefore about **5 h on one thread**.
- A modest design (10 stimuli × 5 excerpts × 5 trials × 60 s) is about 1,250 CPU-hours, or roughly **3 days on 16 threads**. That is unacceptable for iterating.
- **The GPU options:**
  1. **Brian2CUDA 1.0b1.** A pre-release (Dec 2025), GPL-3.0, needs `nvcc` [F]. It is the least new code, but its beta status is a risk and runs go through code generation and compilation in standalone mode.
  2. **A small custom PyTorch/CuPy LIF engine.** It implements the *same equations* with sparse CSR spike propagation and a fixed dt. That is roughly 200 lines, but it must be proven equivalent to Brian2.
- **Recommendation:** benchmark both at stage 3 and keep whichever passes the equivalence test and is faster. Brian2 on CPU stays the **reference** backend forever.

**Environment:**

- On an immutable Linux host, or one whose system Python is too new for the scientific wheels, use an isolated environment.
- Use a **distrobox** container (Fedora or Ubuntu, Python 3.12, CUDA toolkit with nvcc). Pin it with a lockfile; the container image is part of each run's provenance.

---

## 5. Architecture

```
audio file ──► stimulus/  ──► transduction/ ──► engine/ ──► recording (Zarr/Parquet) ──► analysis/ ──► ui/
                (decode,        (antenna model,    (brian2 ref |      + manifest.json            (metrics,      (replay,
                 hash, level)    JON encoders →     gpu backend)                                  stats,         compare,
                                 spike trains to                                                  decoding)      inspect)
                                 FlyWire JON ids)
connectome/ ──► NetworkSpec (neuron table + CSR + signs + selection rule + dataset checksum) ──► engine/
experiments/ orchestrates: protocol → trials (seeds) → runs → manifests
```

### 5.1 Module contracts

- **`connectome/`.** `build(selection) -> NetworkSpec`.
  - Selections are *rules*, never random samples. Examples: "JONs + AMMC + WED", "k hops downstream of JONs", "whole brain".
  - A subnetwork loses its inputs from outside. Boundary neurons are flagged, and the cut is reported as [A].
- **`transduction/`.** `encode(waveform, fs, params, seed) -> {root_id: spike_times}`.
  - It is fully separated from the network, as requested.
  - Encoders:
    - **`fullband_tonotopic`** (**default**; the full-band artificial ear, §3.2b)
    - `poisson_flat` (Shiu-style constant rate, the control)
    - `antenna_v1` (biological antenna: oscillator → JON models)
    - `antenna_v2` (active transducer model)
- **`engine/`.** `run(spec, inputs, params, duration, probes, seed) -> Recording`.
  - Backends: `brian2` (reference) and `gpu`.
  - Every spike is recorded. Membrane potential is recorded only for *probed* neurons, plus region-level means. This is what keeps storage finite.
- **`experiments/`.** Declares protocols in YAML (stimuli × excerpts × trials × conditions) and launches runs.
- **`analysis/`.** Pure functions from recordings to metrics, so results can be recomputed from stored data.
- **`ui/`.** FastAPI backend plus a browser front end: WebGL point cloud at real FlyWire soma positions, uPlot rasters and traces, Web Audio playback in sync with the recording.

### 5.2 Traceability, so that every result can be traced

Each run lives in a content-addressed folder: `runs/<hash>/manifest.json` + `spikes.parquet` + `probes.zarr` + `metrics.json`.

The manifest records:

- git commit and package lockfile
- dataset version and SHA-256 of each table
- the NetworkSpec selection rule and its hash
- encoder name and parameters
- stimulus file SHA-256 **and** a hash of the decoded PCM (an MP3 can decode differently across libraries)
- level calibration, dt, duration
- every seed
- hardware
- the list of [A] assumptions active in the run

**Reproducibility test:** same manifest → bit-identical spikes on the same backend. Across backends, spikes must agree statistically within a tolerance fixed at stage 3.

### 5.3 Model variants: each is a named switch

| Variant | Default | Status |
|---|---|---|
| S0: Shiu reproduction | **on** | validated by the paper |
| +noise (OU current or Poisson background) | off | [A]; needed for any trial-to-trial variability or spontaneous activity |
| +adaptation (adaptive LIF; JON habituation) | off | [A], with parameters from the literature where available |
| +Glu-excitatory | off | sensitivity analysis |
| +distance-based delays | off | [A] |
| +STDP | off | **hypothetical**; flagged in every figure |
| +MB dopamine-gated plasticity | off | stage 6; [U] rule from the literature |

---

## 6. Experimental design and statistics

**Stimulus library** (each item has a fixed hash):

- **Characterisation:**
  - silence
  - pure-tone sweep from 20 Hz to 2 kHz, used to measure the network's tuning curve the way an electrophysiologist would
  - white and pink noise
  - amplitude-modulated (AM) tones at 1–100 Hz modulation rates
  - click trains, as rhythm grids
- **Positive control:** synthetic courtship song (pulse trains at IPI 35 ms, sine song at 150 Hz). Published neural responses exist for it [F: Baker 2022; Pacheco 2021], which makes it **the only stimulus whose model response can be checked against real flies**.
- **Music:** at least 5 excerpts per category, all the same duration.
- **Three surrogates per excerpt:**
  1. phase-randomised with the same power spectrum, which keeps the spectrum and removes temporal structure
  2. envelope-matched noise, which keeps rhythm and removes fine structure
  3. time-reversed
- **Why the surrogates matter:** they let any difference between tracks be attributed to the spectrum, the envelope or the fine structure.

**Controls:**

- Level is normalised in the antennal band.
- Duration is identical across stimuli.
- Onset is ramped to avoid clicks.
- The same NetworkSpec, parameters and initial state are used throughout.
- Seeds are crossed: the encoder seed and the noise seed are varied independently.

**Metrics:**

- firing rate and peri-stimulus time histogram (PSTH) per neuron, cell type and neuropil
- response latency relative to *JON input onset*
- synchrony: spike-count correlation and population Fano factor
- stimulus locking: vector strength, and modulation spectrum of population rate vs the stimulus envelope
- propagation: activation time vs graph distance from the JONs
- population dimensionality (PCA)
- **cross-validated linear decoding, always reported next to the same decoder trained on the JON input layer.** A region "adds" nothing if its decoding is no better than the input's; usually it will be worse.
- representational similarity (RSA) between regions

**Statistics:**

- Permutation tests at the excerpt level.
- Benjamini–Hochberg FDR correction across regions and cell types.
- Effect sizes with confidence intervals.
- The analysis configuration is frozen in the protocol file *before* the runs.

**Words the reports must never use:** "likes", "prefers", "pleasure", "recognises". Reports describe activity and decodability only.

### 6.1 Default music bank and album import ("ranking" tracks)

**Default bank.** It ships as a manifest of URLs + SHA-256 hashes + licences, not as audio files in the repository.

- Only **public-domain or CC0 recordings** are listed (for example Musopen public-domain classical, or CC0 tracks from the Free Music Archive), with the licence of each track recorded.
- The bank also contains the synthetic set from §6.
- Commercial music cannot be redistributed, so the bank cannot cover every genre. Your own files fill that gap through import.

**Import.**

- Formats: FLAC, WAV and MP3 (decoded with libsndfile, plus ffmpeg for MP3).
- A whole folder (an album) becomes one **collection**.
- Each track is hashed, then cut into fixed excerpts: for example 3 × 20 s windows at 25 %, 50 % and 75 % of the track. The excerpt rule is stored in the manifest.
- Each excerpt is level-normalised in the antennal band, otherwise any ranking is just a ranking by loudness.
- Surrogates are generated automatically for every excerpt.

**Ranking: what it can and cannot mean.** The network has no preferences, so "rank the tracks" must always mean "rank by a named, measured quantity". The UI therefore offers one ranking per metric, never a single "score":

| Ranking axis | What it measures |
|---|---|
| Evoked activity | mean population rate above the silence baseline (whole brain, or per neuropil) |
| Propagation reach | fraction of neurons or neuropils driven above threshold, and how many hops from the JONs |
| Rhythmic locking | vector strength of the population rate at the track's own envelope/beat frequencies |
| Distinctiveness | distance of the track's population response from the collection's mean response |
| Reliability | trial-to-trial consistency (needs the noise variant) |

Every ranking is shown with two companions:

1. **Rank confidence intervals.** Ranks are bootstrapped across excerpts and trials, and tied tracks are shown as tied.
2. **Two baseline ranks, side by side.** One comes from the **JON input layer**, the other from the **track's envelope-matched surrogate**.
   - If the network's ranking matches the input-layer ranking, the network adds nothing beyond its sensor.
   - If it matches the surrogate ranking, the order is driven by rhythm/envelope, not by the music's fine structure.

Expect the order mostly to follow bass content and dynamics. That is itself a result.

**Cost.** One album is about 12 tracks × 3 excerpts × 20 s × (1 original + 3 surrogates) ≈ 48 simulated minutes per trial. That is practical at scales S and M; at scale L it waits on the stage-3 benchmarks.

---

## 7. Visualisation: real data only

- **3D anatomical view.** One point per neuron at its FlyWire coordinates, coloured by instantaneous rate or spikes, with excitatory and inhibitory neurons distinguishable.
  - Selecting a neuron shows its inputs and outputs ranked by synapse count, with sign and neurotransmitter confidence.
  - Rendering every edge is impossible; edges are drawn only for the selection.
- **Propagation.** A connection is highlighted only when its presynaptic neuron spiked and its postsynaptic neuron spiked within the delay window. That is a derived event, not an animation.
- **Raster plots** sorted by neuropil and cell type; population rates; membrane traces for probed neurons; a neuropil × time heatmap.
- **Replay** is driven by the audio clock: scrub, loop, and compare two runs side by side or as a difference view.
- **Scale limit.** A live mode streams spikes over a WebSocket at the small scale only. At larger scales, everything is replay.

---

## 8. Simulation scales (all defined by connectome rules, never by random graphs)

| Scale | Selection rule | Expected size | Purpose |
|---|---|---|---|
| S | JONs + neurons receiving ≥N synapses from JONs (1–2 hops), both sides | ~1–5k [U] | prototype, live mode |
| M | All neurons with ≥X% of their synapses in AMMC, WED, AVLP, PVLP, SAD, GNG, plus 3-hop downstream of the JONs | ~20–40k [U] | auditory system study |
| L | Whole brain, v783 | 139,255 [F] | propagation, global effects |

**Benchmark per scale and backend:**

- build time
- peak RAM and VRAM
- wall time per simulated second
- spikes per second
- output size

---

## 9. Dataset acquisition plan

1. **Zenodo 10676866:** `proofread_connections_783.feather`, `proofread_root_ids_783.npy`, and the per-neuron neuropil counts. That is about 1 GB in total, open, CC BY 4.0. Skip the 9.5 GB synapse table at first: synapse coordinates are only needed for distance-based delays.
2. **`flyconnectome/flywire_annotations`** (pinned commit): classification, cell types, side, soma positions.
3. **Neurotransmitter predictions** per neuron, from Codex. A Google sign-in is needed for some apps; the licence of the Codex tables must be checked against flywire.ai/tos [U].
4. **The `philshiu/Drosophila_brain_model` repository** (MIT, pinned commit), for its v630 and v783 tables and the reference code.
5. **Checks after download:** record a checksum for every file, then confirm the neuron count (139,255), the connection count and the JON subtype counts. Any mismatch stops the pipeline.

---

## 10. Staged roadmap (each stage has an exit criterion)

| Stage | Content | Exit criterion |
|---|---|---|
| 0 | distrobox environment, data acquisition, checksums | counts match published numbers |
| 1 | **Reproduce Shiu** with Brian2 on CPU: sugar GRN → MN9, JO-CE → aBN1 (and JO-F not driving aBN1) | qualitative match to the published figures. **Nothing downstream is trusted until this passes.** |
| 2 | Transduction v1 (`fullband_tonotopic` as the default, plus `poisson_flat` and `antenna_v1` as controls), stimulus library with hashes, run manifests, command-line runner at scale S | JON-layer tuning curves are plausible against Patella & Wilson; the determinism test passes |
| 3 | GPU backend (Brian2CUDA vs custom), benchmarks at S, M and L | equivalence to the Brian2 reference; benchmark table published |
| 4 | Analysis and statistics pipeline; first controlled experiment: characterisation set + synthetic song + 2 genres × 5 excerpts + surrogates | report with decoding compared against the input layer, and FDR-corrected comparisons |
| 4b | Default bank manifest (CC0/public domain), FLAC/WAV/MP3 collection import, per-metric ranking with confidence intervals plus input-layer and surrogate baselines | one album ranked end to end, with all baselines shown |
| 5 | UI: replay synced to audio, 3D view, raster, neuron inspector, comparison view, collection/ranking view, export; live mode at scale S | a usability pass with you |
| 6 | Extensions: noise, adaptation, active antenna (v2), Glu sign test, MB plasticity, BANC | each extension reported against S0 |

**Smaller option you can choose instead:** stop after stage 4, with plots in a notebook instead of the web UI. It answers the core research question at about a third of the effort, and the UI can come later on top of the same recordings.

---

## 11. Open questions (unresolved, to track)

1. JON subtype counts and identities in v783 after the retyping in v3.1.0.
2. Antenna best frequency, active-process parameters and the upper frequency limit (primary sources to read: Göpfert & Robert; Nadrowski 2008; Azevedo & Wilson 2017).
3. How to calibrate the digital level to particle velocity and JON firing rates. The published model uses 10–260 Hz input rates; that is our only anchor.
4. The fact that the model is silent without input makes "silence" trivial. Do we enable a noise variant for the baseline? If so, it is an [A] that every comparison inherits.
5. Artificial ear: number of channels (64 or 128), and the frequency-to-JON compression curve (logarithmic/ERB, or matched to measured JON tuning). The per-subtype JON counts from stage 0 decide how many neurons each channel drives.
6. The connectome is female, so male courtship-related auditory processing is outside its scope.
7. Whether Brian2CUDA's beta status and GPL-3.0 licence are acceptable to you (they only matter if you redistribute the code).

---

## 12. Build log: what is implemented and measured (2026-12-03)

### 12.1 Stages 0–1 passed

**Data.**
- Shiu repository: `Connectivity_783.parquet` holds 15,091,983 connections, of which 2,700,513 have ≥5 synapses (matching Dorkenwald [F]).
- 138,639 neurons.
- FlyWire annotations: 1,104 JO neurons are typed (JO-A1…JO-mz).
- Shiu's v630 JON ids carry over to v783: 69 of 70 JO-CE and 60 of 60 JO-F. aBN1 = `SAD093`.

**GPU engine** (`lab/engine.py`, PyTorch).
- It reproduces Brian2 **spike for spike** (4,356 of 4,356 spikes; real subgraph of 4,519 neurons, 346k connections; float64). Test: `tests/test_engine_vs_brian.py`.
- **Finding:** in Brian2, increments that arrive while a neuron is refractory are discarded for `(unless refractory)` variables. That includes synaptic `g += w` and Poisson `v += …` kicks. The published model therefore loses inputs during the 2.2 ms refractory period. The engine reproduces this behaviour; it is now documented as an [A] inherited from the model.

**Stage-1 acceptance test** (`tests/test_stage1_jo_abn1.py`, whole brain, 10 trials of 1 s).
- JO-CE at 20 / 100 / 220 Hz drives aBN1 at 0 / 24.9 / 73.3 Hz.
- JO-F at the same rates drives it at 0 / 0.6 / 5.1 Hz.
- This qualitatively matches Shiu Fig. 5.

**Benchmark** (RTX 3060 Laptop).
- The whole brain uses 175 MiB of VRAM.
- 10 trials × 1 s in 12.3 s with event-driven propagation, i.e. 1.2 s per simulated second for the batch.
- 11 stimuli × 20 s in 273 s.
- Published CPU figure: about 300 s per simulated second per thread.
- **Next optimisation** (not done): CUDA graphs. The loop is still bound by Python and kernel-launch overhead.

### 12.2 Pipeline

| Module | Content |
|---|---|
| `lab/ear.py` | full-band ear (64 ERB channels; per-channel calibration on pink noise; self-test on tones) |
| `lab/stimuli.py` | bank: 11 synthetic sounds plus 11 public-domain recordings with licence and SHA-256 recorded; import of any audio file or folder |
| `lab/analysis.py` | metrics and French narration, every sentence generated from a shown number |
| `run.py` | runs, manifests, rankings |
| `viewer/index.html` | 3D brain at FlyWire positions, raster, ear spectrogram, population rates, neuron inspector (top inputs and outputs from the connectome), all synced to the audio |

**Not done yet:**
- surrogates (phase-randomised and envelope-matched)
- multiple excerpts per track, and bootstrap confidence intervals on ranks
- membrane-potential probes in the viewer
- neuropil-level aggregation
- the biological antenna encoder
- the CUDA-graph speed-up

**Bank caveat:** the public-domain music is mostly 1909–1925 acoustic recordings, with little energy above about 5 kHz. Comparisons with modern recordings mix up genre with recording technology.
