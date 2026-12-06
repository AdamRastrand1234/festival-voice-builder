# Festival Voice Builder

A few years ago, I dreamed of building my own text-to-speech voice. The tools I found required me to write code or record long lists of specific sentences. I wanted to start with an ordinary audio recording and do the rest in a web interface.

That is the idea behind Festival Voice Builder. Upload an audio file, choose **Build Voice**, and train one or more variants of the voice in the recording. Then enter new text in **Type & Talk** to hear how each variant sounds.

## Getting started on Windows

1. Select **Code → Download ZIP** on GitHub and extract the entire ZIP into its own folder on a local drive.
2. Run **`install.bat`**. The installer needs an internet connection to download Festival, NVIDIA Parakeet, Vocos, and a separate portable copy of NVDA into that folder. If a download is interrupted, run `install.bat` again.
3. When installation is complete, run **`run.bat`** to open the app in your default browser. If installation is incomplete, the launcher immediately displays an error and asks you to run `install.bat`.
4. Choose **New Voice**, upload a recording, and select **Build Voice**. After training, you can compare variants in **Type & Talk** and download the audio as WAV files.

The app is intended for Windows 11 and Windows 10 version 2004 or later, on x64. Installation was tested on Windows 11. Allow at least 15 GB of free space for installation and more for larger voice projects.

## Voice variants and NVDA

You can train variants of the same voice project with CLUNITS, Multisyn, Hybrid Unit Selection, Neural Unit Selection, Standard ClusterGen, Random Forest ClusterGen, and HMM/HTS. Each method trains one variant at Maximum Quality. Compare variants using the same text to hear how the methods sound with your recording.

**Neural Unit Selection** starts with the same recorded units and search as Hybrid Unit Selection. Build Voice learns timing and acoustic transitions from continuous phrases in your recording. The acoustic model uses the selected units' spectra, phonemes and timing to reconstruct the entire phrase. Vocos generates a continuous waveform. Its decoder adapts to your recordings when adaptation improves reconstruction on held-out clips. During playback, the selected recordings also guide the strength and clarity of voiced sounds at the predicted pitch and timing. The renderer smooths changes in timbre where two excerpts meet within the same voiced sound. Earlier phrase-model voices get this playback improvement automatically. Rebuild an older Neural Unit Selection variant to train the phrase model from its prepared recordings. [SelectTTS](https://arxiv.org/abs/2408.17432) · [Vocos](https://github.com/gemelo-ai/vocos)

Use **Voice Settings → Manage Variants** to enable completed variants for **Festival Speech Synthesizer** in NVDA. In NVDA, **Voice** selects the project and **Variant** selects the trained model by method. Models trained with earlier quality settings show their original quality label. **Delete Voice** in the web interface removes the project and all its variants. The [quick-start guide](START-HERE.txt) explains how to install the add-on in the portable copy of NVDA.

Use **Cancel voice build** to stop training and keep completed checkpoints and variants. Closing the last Festival browser tab cancels active web jobs. In **Review Transcript**, you can edit clips across several pages and save the corrections together with **Save All**.

## Portable installation

Speech recognition, training, and synthesis run locally after installation. Dependencies, models, and voice projects are stored in the application folder. Close the portable copy of NVDA and run `stop.bat` before moving or deleting the folder.
