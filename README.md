# Festival Voice Builder

**Train a custom text-to-speech (TTS) voice from your own recordings on Windows.** Festival Voice Builder is a free, open-source web interface for Festival and FestVox. It runs on your PC. Add a WAV file, compare six voice training methods, then export new speech as WAV or use your voice in the NVDA screen reader.

[Download ZIP for Windows](https://github.com/AdamRastrand1234/festival-voice-builder/archive/refs/heads/main.zip) · [Installation](#getting-started-on-windows) · [Train a voice from a recording](https://adamrastrand1234.github.io/festival-voice-builder/voice-training/) · [Set up the NVDA add-on](https://adamrastrand1234.github.io/festival-voice-builder/nvda/)

**Svenska** · [Skapa svensk talsyntes med din egen röst](https://adamrastrand1234.github.io/festival-voice-builder/sv/). [Träna en röst från en ljudfil](https://adamrastrand1234.github.io/festival-voice-builder/sv/skapa-rost/) eller [använd rösten i NVDA](https://adamrastrand1234.github.io/festival-voice-builder/sv/nvda/). Efter installationen körs taligenkänning, träning och uppläsning lokalt.

## What can I do with Festival Voice Builder?

- **Train from speech or a dataset.** Import audio, video or an [LJSpeech ZIP](https://adamrastrand1234.github.io/festival-voice-builder/voice-training/#ljspeech). Review the transcript and adjust how names and numbers are read.
- **Compare voices.** Listen to one sentence using [CLUNITS, Multisyn and Hybrid Unit Selection](#searching-recorded-units), or try [ClusterGen and HMM / HTS](#voice-variants-and-nvda).
- **Use text to speech offline.** The [Windows app](https://adamrastrand1234.github.io/festival-voice-builder/) includes a portable copy of NVDA and the Festival Speech Synthesizer add-on. Setup downloads the required components.

## Why I built it

A few years ago, I dreamed of building my own text-to-speech voice. The tools I found required me to write code or record long lists of specific sentences. I wanted to start with an ordinary audio recording and do the rest in a web interface.

That is the idea behind Festival Voice Builder. Upload an audio file, choose **Build Voice**, and train one or more variants of the voice in the recording. Then enter new text in **Type & Talk** to hear how each variant sounds.

## Getting started on Windows

1. Select **Code → Download ZIP** on GitHub and extract the entire ZIP into its own folder on a local drive.
2. Run **`install.bat`**. The first installation needs an internet connection and downloads the required components into that folder, including Festival, Klang Pianissimo, and a separate portable copy of NVDA. If a download is interrupted, run `install.bat` again to resume it.
3. When installation is complete, run **`run.bat`** to open the app in your default browser. The launcher installs missing speech runtime components, including Vocos, when you first run an older installation after updating. This setup needs an internet connection. Run `install.bat` to restore other missing components.
4. Choose **New Voice**, upload a recording, and select **Build Voice**. After training, you can compare variants in **Type & Talk** and download the audio as WAV files.

The app is intended for Windows 11 and Windows 10 version 2004 or later, on x64. Installation was tested on Windows 11. Allow at least 15 GB of free space for installation and more for larger voice projects.

**Prepare Transcript** and **Build Voice** show 0–100% progress alongside the current step. Preparation uses [Klang Pianissimo](https://huggingface.co/KlangAI/pianissimo-sv) for every language setting. Klang trained and evaluated the model for Swedish.

Run `install.bat` after updating to install GPU support on a Windows system with a compatible NVIDIA driver. **Auto** uses Pianissimo FP16 on CUDA when available and Pianissimo INT8 on the CPU otherwise. Choose **NVIDIA CUDA** or **CPU** in **Preparation settings** to set the device explicitly. The transcription step shows which device it is using.

## Spoken numbers and punctuation

New transcripts spell out numbers, percentages and mathematical symbols in the selected or detected language. For example, Swedish `25%` becomes “tjugofem procent” and `2 + 3 = 5` becomes “två plus tre lika med fem”. If a recording contains mostly numbers, choose its language in **Preparation settings** before preparing it.

If Pianissimo writes digits for a stand-alone integer, the app rechecks that audio span and keeps a spoken form it can match to the same value. When a reading cannot be recovered, it spells out the value using the language and context. In Swedish, `år 2002` becomes “år tjugohundratvå” and `år 2022` becomes “år tjugohundratjugotvå” by default. A literal slash is read by name and a slash inside an equation can be read as division.

Ordinary punctuation stays in place. If Pianissimo writes a punctuation mark where the recording contains speech, the app checks that short passage again for the spoken name of the mark. You can correct missed words and preferred readings in **Review Transcript**.

Training, transcript exports and LJSpeech exports use the same text. In a timed export, several spoken words can share a single original time span. Token timestamps retain the recognizer’s original text.

If you are updating an older installation, run `install.bat` once to install the number converter. Existing prepared transcripts stay unchanged. Newly imported labels and saved corrections also expand numbers and symbols.

## Voice variants and NVDA

You can train variants of the same voice project with CLUNITS, Multisyn, Hybrid Unit Selection, Standard ClusterGen, Random Forest ClusterGen, and HMM / HTS. Each method trains one variant at Maximum Quality. Both ClusterGen methods and HMM / HTS use [Vocos](https://huggingface.co/charactr/vocos-mel-24khz) for waveform synthesis. The app builds Vocos input from each model's predicted F0 and mel-cepstra. The model runs locally on the CPU and the app returns 22,050 Hz WAV audio.

All training methods share phone timings from Montreal Forced Aligner (MFA). In each of the 25 supported languages, MFA trains locally on the prepared clips using the same eSpeak NG pronunciations that Festival uses for text input. New alignments require three acoustic states per speech sound to avoid collapsing a phone to one frame. Clips with usable alignments are reused across variants. Run `stop.bat` before updating an existing installation with `install.bat`. Rebuild a previously trained variant in **Voice Settings → Manage Variants** to use the new timings.

### Searching recorded units

CLUNITS, Multisyn and Hybrid consider every matching recording at each step. The number of candidates depends on the text and the recordings. A larger inventory can make synthesis slower, especially for common sounds.

* **CLUNITS** uses a decision tree to identify likely recordings of a whole phone. The search can choose any recorded instance of that phone, including one outside the predicted cluster. It favors natural continuations and compares the sound at possible joins. Festival then joins the selected recordings.
* **Multisyn** searches the recorded transitions between pairs of phones (diphones). Both pruning beams are disabled so that a locally expensive choice can still win on the cost of the whole sequence.

The first use of an older CLUNITS voice builds a local acoustic index. Rebuild it in **Manage Variants** to retain every training example in the decision tree. Older Multisyn voices use the full search immediately. **Audio Units** automatically indexes their final diphones, including pauses split by Festival.

### Hybrid Unit Selection

The hybrid network predicts acoustic features from neighboring sounds, stress and position in the phrase. It trains for up to 200 epochs, checking its predictions on a separate set of whole clips after each epoch. Training stops after 20 epochs without a meaningful improvement. The saved network uses the weights from the epoch with the lowest validation error. Use **Type & Talk** to judge how the voice sounds on new text.

The search considers every matching recorded half-phone. It favors continuous stretches of speech and compares pitch, voicing, level and timbre at potential joins. Continuous audio is copied directly. Where the source changes, the engine aligns the waveforms and crossfades at most 4 milliseconds.

Previously built hybrid voices can use the full search immediately. Rebuild them to train the phrase-aware network and measure each recording's word boundaries and pitch at the joins.

### Other variants and NVDA

Existing ClusterGen and HMM / HTS models use Vocos for new speech after the runtime update. Training uses the available CPU threads for independent work and limits memory-intensive stages to fit available RAM. On Windows, the training processes and engine run at reduced priority so other apps can take priority when they need CPU time. The two ClusterGen methods share prepared training data and reuse a duration tree when its inputs and fitting settings match. The build shows how many pitch and spectral trees have finished.

Use **Voice Settings → Manage Variants** to enable completed variants for **Festival Speech Synthesizer** in NVDA. In NVDA, **Voice** selects the project and **Variant** selects the trained model by method. Models trained with earlier quality settings show their original quality label. **Delete Voice** in the web interface removes the project and all its variants. The [quick-start guide](START-HERE.txt) explains how to install the add-on in the portable copy of NVDA.

Use **Cancel voice build** to stop training and keep completed checkpoints and variants. Random Forest can reuse completed trees when a build resumes with the same training inputs. Closing the last Festival browser tab cancels active web jobs. In **Review Transcript**, you can edit clips across several pages and save the corrections together with **Save All**.

## Portable installation

Speech recognition, training, and synthesis run locally after installation. Dependencies, models, and voice projects are stored in the application folder. Close the portable copy of NVDA and run `stop.bat` before moving or deleting the folder.
