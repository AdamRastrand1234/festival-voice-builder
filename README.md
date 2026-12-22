# Festival Voice Builder

A few years ago, I dreamed of building my own text-to-speech voice. The tools I found required me to write code or record long lists of specific sentences. I wanted to start with an ordinary audio recording and do the rest in a web interface.

That is the idea behind Festival Voice Builder. Upload an audio file, choose **Build Voice**, and train one or more variants of the voice in the recording. Then enter new text in **Type & Talk** to hear how each variant sounds.

## Getting started on Windows

1. Select **Code → Download ZIP** on GitHub and extract the entire ZIP into its own folder on a local drive.
2. Run **`install.bat`**. The first installation needs an internet connection and downloads the required components into that folder, including Festival, Klang Pianissimo, and a separate portable copy of NVDA. If a download is interrupted, run `install.bat` again to resume it.
3. When installation is complete, run **`run.bat`** to open the app in your default browser. If installation is incomplete, the launcher immediately displays an error and asks you to run `install.bat`.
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

You can train variants of the same voice project with CLUNITS, Multisyn, Hybrid Unit Selection, WORLD with a decision tree, and WORLD with a random forest. Each method trains one variant at Maximum Quality. The WORLD variants predict pitch, spectral envelope, and aperiodicity separately for waveform synthesis.

All training methods share phone timings from Montreal Forced Aligner (MFA). In each of the 25 supported languages, MFA trains locally on the prepared clips using the same eSpeak NG pronunciations that Festival uses for text input. Clips with usable alignments are reused across variants. Run `stop.bat` before updating an existing installation with `install.bat` to install MFA and WORLD in its Linux guest. Rebuild previously trained unit-selection variants to use MFA timing.

The WORLD variants share acoustic analysis. Clips with identical audio, phone timing, and frame selection reuse one analysis while keeping every clip's observations for model fitting.

Existing ClusterGen and HMM/HTS variants are available for playback. The Linux engine's `train --legacy-vocoder` flag can also build those original vocoders for comparison using the same MFA timing as the WORLD variants. ClusterGen uses Wagon's parallel split scoring and a shorter diagnostic report for pause spectra. It fits the models on the full training frames with their original settings.

Use **Voice Settings → Manage Variants** to enable completed variants for **Festival Speech Synthesizer** in NVDA. In NVDA, **Voice** selects the project and **Variant** selects the trained model by method. Models trained with earlier quality settings show their original quality label. **Delete Voice** in the web interface removes the project and all its variants. The [quick-start guide](START-HERE.txt) explains how to install the add-on in the portable copy of NVDA.

Use **Cancel voice build** to stop training and keep completed checkpoints and variants. Closing the last Festival browser tab cancels active web jobs. In **Review Transcript**, you can edit clips across several pages and save the corrections together with **Save All**.

## Portable installation

Speech recognition, training, and synthesis run locally after installation. Dependencies, models, and voice projects are stored in the application folder. Close the portable copy of NVDA and run `stop.bat` before moving or deleting the folder.
