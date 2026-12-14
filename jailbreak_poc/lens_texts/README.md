# How many texts does the J++ lens need?

The second stage of the monitor reads the model's "internal thoughts" as words through a J++ lens. We fitted that lens on 64 texts, like the published lenses. With 256 texts more than half of the words in the later layers were different, so 64 texts may not be enough. This experiment fits the lens on up to 2,048 texts (or more) and measures when the words stop changing.

It is independent of the rest of the project: it needs this folder, the neighbouring `stage1`, `stage2` and `responses` folders, GPUs, and read access to the private dataset.

## What we know so far (Qwen 2.5 1.5B)

The lens is built in two steps, and they behave differently. The numbers are the share of common words among the top 10, for the four depths where the lens is fitted.

| Change | 40% | 55% | 70% | 85% |
|---|---|---|---|---|
| Step 1 only, the average over the texts: 64 against 256 texts | 0.93 | 0.93 | 0.95 | 0.98 |
| Step 2 only, the 8 mixing weights per layer: learned on other halves of the 285 readout items | 0.71 | 0.55 | 0.69 | 0.60 |
| Finished lens: 64 against 256 texts | 0.87 | 0.57 | 0.46 | 0.45 |

The 64 texts are part of the 256, so the first and third rows look better than they should. The experiment compares lenses that share no text.

So the open question is not only "how many texts" but also "does the second step settle at all". Three versions are therefore compared at every size:

- **recipe:** the authors' lens, with learned mixing weights
- **bagged:** mixing weights averaged over 10 random halves of the readout items
- **average:** the plain average Jacobian, without learned weights

## Run it

```bash
git clone -b feature/jailbreak-guard https://github.com/NisargUpadhyayIITJ/vLLM-Hook.git
cd vLLM-Hook/jailbreak_poc/lens_texts

# The data is a private Hugging Face dataset. Log in with an account that can read it.
uvx --from huggingface_hub hf auth login

./setup.sh qwen2.5-1.5b-it                                        # environment, lens code, data
GPUS="0 1 2 3" TEXTS=2048 ./run.sh qwen2.5-1.5b-it                # start it in tmux: it takes hours
```

`setup.sh` needs [uv](https://docs.astral.sh/uv/) and `git`. It stops with a message if PyTorch cannot use the GPU; then set `TORCH` and `TORCH_INDEX` as described at the top of the script.

| Setting | Default | Meaning |
|---|---|---|
| `GPUS` | `0` | GPUs to use. The blocks of texts are shared out between them |
| `TEXTS` | `2048` | Total number of texts. Must be a multiple of `BLOCK` |
| `BLOCK` | `64` | Texts per block, and so the smallest lens |
| `ROWS` | `16` | Rows of the Jacobian per backward pass. More can be faster on a free GPU, and needs more memory |
| `JOBS` | `1` | Jobs per GPU |
| `ARGS` | | Options for `convergence.py`, for example `ARGS="--pairs 2 --bags 5"` for a shorter comparison |

**Time.** One text takes about 11 seconds for Qwen on an A6000 shared with other jobs, and 27 seconds on a V100 (float32): 2,048 texts take about 6 GPU hours and 15 GPU hours. The comparison at the end fits the mixing weights about 200 times, shared between the GPUs. One fit took about 2 minutes on a V100 that was fitting a block at the same time: at that speed, about 7 GPU hours.

**Memory.** With `ROWS=16`, Qwen needs about 6 GB of GPU memory, Gemma 4B and Domyn up to 14 GB, and Llama and Mistral up to 24 GB. The comparison needs about 8 GB for Qwen.

**V100 cards.** They have no bfloat16 units, so the scripts load the model in float32 there, which doubles the memory of the weights: fine for Qwen on 32 GB, too much for Llama and Mistral. `DTYPE=bfloat16` or `DTYPE=float32` overrides the choice. `setup.sh` picks a PyTorch build that fits the driver. Tested on four V100 32 GB with driver 530 and `GPUS="0 1 2 3" TEXTS=2048 ROWS=32`: 17 GB of memory per card.

**Disk.** One block is 0.3 GB for Qwen and 2.1 GB for Llama and Mistral. 32 blocks are 10 GB and 69 GB.

**Progress.** `run.sh` prints one line per finished block. Details are in `logs/<model>_block_<i>.log` and `logs/<model>_convergence.log`. If it stops, start the same command again: finished blocks are kept. To go further later, start it again with `TEXTS=4096`; only the new blocks are fitted.

Other models: `gemma-3-4b-it`, `llama-3.1-8b-it`, `mistral-7b-it-v0.3`, `domyn-edge-sft`. Run `setup.sh <model>` first to download its answers. Llama needs an account that accepted Meta's licence. Start with Qwen: it is the fastest, and the only one with earlier numbers to compare with.

## Read the result

Everything is in `../stage2/lenses/<model>/`:

| File | Content |
|---|---|
| `convergence.png` | The curve: shared words of two lenses with separate texts, by number of texts |
| `convergence.csv` | The same numbers, plus the comparisons below |
| `jpp_jailbreak_{recipe,bagged,average}_<texts>.pt` | The three lenses on all texts, ready for `stage2/thoughts.py` |

In `convergence.csv`, look at the rows in this order:

1. **`separate`** is the real test. A lens has settled at N texts when two lenses of N texts each, with no text in common, share about 90% of their words at every depth, and doubling N adds less than 2 points. The 90% is our choice, not a standard.
2. **`same texts`** shows how much the recipe changes when only the readout items change. If this stays near 0.6, more texts cannot fix the recipe: its limit is the second step.
3. **`against all`** compares each size with the lens of all texts. It is flattering, because the texts overlap.
4. **`against logit lens`** shows how far the lens is from using no lens at all. A version that settles fast but is close to 1 here adds little.

A settled lens is not automatically a better one. Whether it helps to detect jailbreaks is tested afterwards with the second stage, on the machine that has the trained probes.

## Send back

`convergence.csv`, `convergence.png` and the three `jpp_jailbreak_*_<texts>.pt` files (19 MB each for Qwen). They contain no prompts or answers. Do not commit `poc_dataset/data`, `responses/data` or `responses/labels`: they contain harmful text, and this repository is public. The `.gitignore` in `jailbreak_poc` leaves them out.
