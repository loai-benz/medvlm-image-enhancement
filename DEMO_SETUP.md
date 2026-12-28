# Desktop demo

Open **Chest X-ray (TB)** for Loai’s original workflow. Open **Brain MRI (dementia)** to compare one real OASIS-1 example before and after one of 26 techniques. Both tabs default to MedGemma 1.5 4B on the same local Ollama server.

## Start the app

Install uv and use Python 3.11 or later. From the directory containing `app.py`, run

```sh
uv sync --frozen
uv run --frozen python app.py
```

Open <http://127.0.0.1:7860>. The launchers `./run_demo.sh` and `run_demo.bat` also start the app. Keep the server local.

The private bundle includes `mri_examples/manifest.json` beside `app.py`. With a code-only checkout, extract the separate private example pack there or set `MRI_EXAMPLES_DIR` to the folder containing the manifest before starting the app. Without the pack, the MRI tab shows setup instructions and the TB tab remains available. Keep the examples and the combined ZIP private.

### Build the private examples from OASIS-1

If you have access to the OASIS-1 files under `data/oasis/`, run the following command from a source checkout.
The [download script](scripts/download_oasis.sh) documents the expected files.

```sh
uv run --frozen python -m scripts.prepare_mri_examples
```

This builds and verifies the four examples in `mri_examples/` and refuses to overwrite an existing folder.

## Compare MRI images

Select a case and technique. Move the slider to inspect the same slice in each image. The optional gallery shows all 26 versions of the selected slice. Browsing the images needs no model.

**Compare** sends the original nine slices together, then the selected nine enhanced slices together. The app reuses cached replies within the session. It compares each parsed answer to the reference for this example. A single example cannot establish a change in accuracy. The nine-image technical trial has an unresolved control failure. Treat live replies as exploratory.

The [recorded results](docs/mri-screen.md) used a separate llama-server run for MedGemma and two contrastive models. The app makes live Ollama requests and does not replay those scores.

## Enable live answers

Use a single local Ollama server at `127.0.0.1:11434`. For MRI comparisons the study uses an 8,192-token context. If Ollama already runs as a service, configure its environment and restart it. Otherwise start it in a separate terminal with

```sh
OLLAMA_CONTEXT_LENGTH=8192 ollama serve
```

In PowerShell, set `$env:OLLAMA_CONTEXT_LENGTH = "8192"` before running `ollama serve`. In another terminal, run `ollama pull medgemma1.5:4b`. The MRI tab checks the active context and model version on each new prediction. It limits generation to 32 tokens and rejects incomplete responses.

## Verify without inference

```sh
uv run --frozen python -m pytest -q tests/test_app.py tests/test_demo_mri.py
```

The tests simulate model replies. With the pack installed, they also verify the pixels and order of all 972 images across four cases, 27 conditions and nine slices. The pack check skips when the examples are absent.
