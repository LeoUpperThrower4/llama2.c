# Trace a prediction in llama2.c

What comes after “Once upon a time, there was a”? Record a short run, then follow the numbers that led to the next token. The viewer reads values captured by [run.c](../run.c) during inference. Once generated, the HTML works offline without the model, Python or a web server.

## 1. Build and record

On macOS or Linux, start with Git, a C compiler, Make and curl. The repository includes `tokenizer.bin`. The command below downloads the matching TinyStories checkpoint (about 60 MB).

```bash
git clone https://github.com/LeoUpperThrower4/llama2.c.git
cd llama2.c
make run
curl -fL https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin -o stories15M.bin
./run stories15M.bin -i "Once upon a time, there was a" -s 42 -n 14 -a trace.html
```

Open `trace.html` in a browser. Double-click it, run `open trace.html` on macOS, or run `xdg-open trace.html` on a Linux desktop.

`-i` sets the prompt, `-s` fixes the sampling seed, `-n` limits the **total forward passes**, including the prompt, and `-a` names a **new** output file. Omit `-a` for normal generation.

## 2. Follow the first prediction

The viewer starts on the last prompt token. Earlier positions already have a known next token, so the runner skips sampling there. The top strip shows the inputs for the whole recorded run. Click any of them to change the position you're inspecting.

Use the green arrow button to advance in execution order. It alternates **Attention** and **FFN** through all six layers. Click a numbered tab to jump straight to a stage.

| Stage | What to try |
| --- | --- |
| **Prompt & IDs** | Find `·a` at position 8. The dot represents a space. Its ID is 263; BOS at position 0 is the beginning-of-sequence token. |
| **Embedding** | Hover over the cells of row 263 from the embedding table. The 288 values form one vector, wrapped across the screen. |
| **Attention** | Pick a layer and head, then click a cell. Its row is the query and its column is the key. The viewer shows `dot(q, k) / √48`, the attention weight, and the weighted value that contributes to the head output. Blank cells are future positions. |
| **FFN** | Move the dimension slider to inspect `SiLU(gate) × up` for one of 768 hidden units. The down projection returns to 288 dimensions before the residual addition. |
| **Logits** | Compare the scores for candidate tokens. The highlighted row shows the next token in the recording and the vector products that produced its score. |
| **Softmax** | See how the temperature-scaled scores become probabilities across all 32,000 IDs. |
| **Top-p** | Compare the cumulative probability to the cutoff, then locate the random draw within the chosen token's orange interval. |

In the run below, `·little` had a 59.64% probability before filtering. With `-p 0.9`, the runner kept 60 tokens totaling 90.11%. That gave `·little` about 66.19% of the retained distribution. The draw of 0.33909 landed in its interval. Click **Next token** to follow ID 2217 back through the embedding table.

![Top-p cutoff, sampled interval and ranked candidates for the example prompt](../assets/trace-sampling.png)

## 3. Try a different sampler

Keep the prompt and seed fixed and change one setting at a time. Each run needs its own filename.

```bash
# Sharpen the distribution before top-p filtering.
./run stories15M.bin -i "Once upon a time, there was a" -s 42 -n 14 -t 0.7 -a cooler.html

# Sample from the full distribution, without top-p filtering.
./run stories15M.bin -i "Once upon a time, there was a" -s 42 -n 14 -p 1 -a full.html

# Greedy decoding picks the largest logit and skips both softmax and top-p.
./run stories15M.bin -i "Once upon a time, there was a" -n 14 -t 0 -a greedy.html
```

## Troubleshooting and privacy

- **File exists:** choose a new path. The runner refuses to overwrite an existing file.
- **Missing `doc/inference.html.in` or `tokenizer.bin`:** run the command from the repository root. The viewer template is needed only while recording.
- **No sampling shown:** select the last prompt token or a generated token. If the prompt was cut short, increase `-n`. The final prediction has no embedding in the trace until it is used as an input in another forward pass.
- **Large files:** start with 10–20 steps. The example is about 14 MB. Capturing every layer and vocabulary score slows inference. Tracing is available in `./run` generate mode, not `./runq` or chat mode.
- **Before sharing:** the HTML contains your prompt, vocabulary, model activations, classifier rows and sampling data. Treat it as private if any of those are sensitive. Generated HTML files at the repository root are ignored by Git.
