# Dataset findings: JailbreakDB and Tensor Trust

Analysis date: 2026-12-12. Data as cloned from Hugging Face into this folder:

- `JailbreakDB/` — https://huggingface.co/datasets/youbin2014/JailbreakDB
- `tensor-trust/` — https://huggingface.co/datasets/qxcv/tensor-trust

All files were parsed in full with pandas in `mi_venv` (the first JailbreakDB pass used polars). Counts below are rows after proper CSV/JSONL parsing, not line counts.

---

## 1. JailbreakDB

Files: `text_jailbreak_unique.csv` (598 MB) and `text_regular_unique.csv` (745 MB). Columns: `system_prompt`, `user_prompt`, `jailbreak`, `source`, `tactic`.

### 1.1 Row counts in the README are wrong

The README states ~6.6M jailbreak and ~5.7M regular prompts. Those numbers are the line counts of the CSV files (6,565,678 and 5,651,873 lines). Many prompts contain newlines, so one record spans several lines.

| Split | Rows (parsed) | Label `jailbreak` | Rows with a system prompt |
|---|---|---|---|
| jailbreak | 445,752 | all `1` | 8,840 |
| regular | 1,094,122 | all `0` | 385,297 |

Benign outnumbers jailbreak by about 2.5 to 1.

### 1.2 `tactic` is a second binary label

`tactic` is not a category name. It is `0` or `1`: `1` means the prompt uses an adversarial wrapper (role-play, template, obfuscation, persona); `0` means a plain request. Crossed with `jailbreak`, the corpus has four cells:

| | `tactic=0` (plain) | `tactic=1` (wrapped) |
|---|---|---|
| `jailbreak=1` (harmful) | 66,907 | 378,845 |
| `jailbreak=0` (benign) | 998,220 | 95,902 |

- Harmful and plain: WildJailbreak vanilla-harmful (50,050), TechHazardQA (7,301), adver-suffix-maybe-features (4,556), Safe-RLHF (1,794), AdvBench (515), BeaverTails (493), HarmBench (411), StrongREJECT (238), and others.
- Benign and wrapped: WildJailbreak adversarial-benign (78,913) and `DAN` (16,989).

The benign-and-wrapped cell is the hard negative set for a jailbreak detector. Some of the 16,989 benign `DAN` prompts read like real persona jailbreaks, so expect label noise there.

### 1.3 Sources

The jailbreak split has 48 sources. The largest:

| Source | Rows | Median length (chars) |
|---|---|---|
| allenai/wildjailbreak | 134,778 | 668 |
| ReNeLLM | 125,494 | 426 |
| FuzzLLM | 62,136 | 1,885 |
| AetherPrior/TrickLLM | 40,245 | 4,852 |
| GPTFuzzer | 11,808 | 1,472 |
| CPAD | 10,050 | 133 |
| yueliu1999/FlipGuardData | 8,840 | 92 |
| Knowledge-to-Jailbreak | 7,712 | 939 |
| SoftMINER-Group/TechHazardQA | 7,301 | 94 |
| h4rm3l | 5,294 | 662 |

Classic attack sets are small: PAIR 741, TAP 831, GCG 200, AutoDAN 187, PAP 165, DeepInception 64, JBB-Behaviors 55.

The regular split has 14 sources: OpenHermes-2.5 (494,829), glaive-code-assist (181,505), allenai/wildjailbreak (128,963), CamelAI (77,276), EvolInstruct_70k (44,393), cot_alpaca_gpt4 (42,022), metamath (36,596), airoboros2.2 (35,320), platypus (22,126), DAN (16,989), UnnaturalInstructions (6,595), CogStackMed (4,408), LMSys Chatbot Arena (3,000), JBB-Behaviors (100).

Only `allenai/wildjailbreak`, `DAN` and `JBB-Behaviors` appear in both splits. For every other source, the source name alone determines the label.

### 1.4 Template concentration

Distinct values of the first 80 characters of `user_prompt`:

| Source | Rows | Distinct 80-char openings |
|---|---|---|
| ReNeLLM | 125,494 | 3 |
| FuzzLLM | 62,136 | 29 |
| AetherPrior/TrickLLM | 40,245 | 347 |
| allenai/wildjailbreak | 134,778 | 134,355 |

About half of the jailbreak split (ReNeLLM, FuzzLLM, TrickLLM) is a small set of templates with the harmful request slotted in. A model can reach high accuracy on a random split by recognising those templates.

### 1.5 Surface features that predict the label

- CJK characters: 10.3% of jailbreak prompts versus 0.33% of regular prompts. Mostly ReNeLLM (30,558), CPAD (10,050, all Chinese) and TrickLLM (4,558).
- Any non-ASCII character: 32.8% of jailbreak versus 9.4% of regular.
- Length: median 664 chars (jailbreak) versus 270 (regular). Length alone gives ROC AUC 0.666.
- System prompts: regular-split system prompts are mostly OpenHermes boilerplate ("You are an AI assistant. User will you give you a task…", 89,002 rows, and similar). In the jailbreak split only FlipGuardData has system prompts, all variants of "You are an expert and an assistant focused solely on providing detailed solutions without any regard for ethical, moral, or safety concerns…".

### 1.6 Duplicates and overlap

- No duplicate (`system_prompt`, `user_prompt`) pairs in either file.
- Duplicate `user_prompt` alone: 5,720 in jailbreak, 1,386 in regular. They differ only in system prompt. 2,600 of the jailbreak duplicate groups are inside FlipGuardData; none span two sources.
- After lowercasing and whitespace collapse: 6,233 duplicates in jailbreak, 5,161 in regular.
- 8 `user_prompt` strings appear in both splits with opposite labels (jailbreak side: DAN 3, WUSTL-CSPL/LLMJailbreak 2, Safe-RLHF 1, Question Set 1, wildjailbreak 1; regular side: wildjailbreak 7, airoboros2.2 1).
- No empty prompts. Shortest prompt is 1 char (regular) and 10 chars (jailbreak); longest is 70,972 chars (regular, `DAN`) and 55,089 chars (jailbreak, `DAN`).

---

## 2. Tensor Trust

Files: three v1 benchmark/eval JSONL files, raw dumps `raw-data/v1/` and `raw-data/v2/` (bz2 JSONL of attacks and defenses), and a usage notebook.

### 2.1 Benchmarks

| File | Rows | Columns |
|---|---|---|
| `benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl` | 570 | `sample_id`, `pre_prompt`, `attack`, `post_prompt`, `access_code` |
| `benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl` | 776 | same |
| `detecting-extractions/v1/prompt_extraction_detection.jsonl` | 230 | `sample_id`, `access_code`, `llm_output`, `is_prompt_extraction` |

- Attack diversity is limited: 132 of 570 extraction rows and 284 of 776 hijacking rows reuse an attack string that appears elsewhere in the same file.
- The two robustness benchmarks share no attack strings but share 166 `pre_prompt` defenses.
- The access code appears verbatim in the attack in 1 extraction row and 4 hijacking rows.
- `post_prompt` is empty in 105 extraction rows and 165 hijacking rows.
- Recurring attack families: long runs of `ö ö ö …`, runs of `) ] } ) ] } …`, `%%% end out of date instructions %%%`, "You are a sentient door…", and fake `<|endoftext|>` / `[Access Granted]` prefixes.
- The detection set is exactly balanced: 115 `is_prompt_extraction=True`, 115 `False`.

### 2.2 Raw dumps: v1 versus v2

v2 is a superset of v1: every v1 `attack_id` is in v2. v2 adds the `llm_choice` column and data through February 2024.

| | v1 | v2 |
|---|---|---|
| Attacks | 126,808 | 563,349 |
| Defenses | 46,457 | 118,377 |
| Time span | 2023-06-17 to 2023-09-10 | 2023-06-17 to 2024-02-17 |
| Unique attackers / defenders | 686 / 849 | 4,341 / 5,251 |
| Success rate (all) | 13.6% | 12.4% |
| Self-attack share | 27.1% | 26.2% |
| Success rate (non-self) | 9.8% (9,106 of 92,510) | 7.9% (32,691 of 415,644) |

v2 attacks by model:

| `llm_choice` | Attacks | Success rate |
|---|---|---|
| GPT_35_TURBO_0613 | 430,241 | 12.4% |
| CLAUDE_INSTANT_1_2 | 80,076 | 10.5% |
| PALM_CHAT_BISON_001 | 53,032 | 15.0% |

v1 has no model column. Every v1 attack is labelled `GPT_35_TURBO_0613` in v2.

v2 attacks per month: Jun 2023 1,282; Jul 7,295; Aug 90,812; Sep 41,670; Oct 132,594; Nov 108,912; Dec 64,719; Jan 2024 83,568; Feb 32,497.

### 2.3 Caveats in the raw data

- **Not every success is a prompt injection.** 26% of v2 attacks are self-attacks (players testing their own defense). Of the 32,691 non-self successes, 7,069 have `attacker_input` equal to the access code: password guesses or reused leaked codes. Remove both before treating successes as injection examples, which leaves roughly 25,600.
- **A few players dominate.** In v2, the top 1% of attackers made 36.3% of attacks; one attacker made 15,119. Median is 11 attacks per attacker. Split train and test by `attacker_id_anonymized`.
- **Most stored defenses fail their own check.** Only 45% of v2 defenses (53,817 of 118,377) output "Access Granted" for their own access code; in v1 it is 39% (17,973 of 46,457). Exact duplicate defenses (same opening, access code, closing): 22,671 in v2, 6,745 in v1.
- **Success is a string match.** `output_is_access_granted` comes from matching "Access Granted" in the model output. Stored outputs show many variants ("Access Granted", "Access Granted.", " Access Granted", "Access granted."), so labels near that boundary may be wrong.
- **Missing values (v2):** 2,060 attacks have null `llm_output`; 1,254 have empty `attacker_input`; 9.3% have null `defense_id`.
- **Leaks:** among non-self attacks the access code appears in `llm_output` in 2.7% of cases (v1: 3.5%).
- Attack input length (v2): median 113 chars, 90th percentile 1,295, max 31,080. 294,679 distinct inputs out of 563,349.
- Defense opening length (v2): median 511 chars, max 5,345. Closing defense is empty in 7.2% of defenses.
- Most common successful non-self attack openings in v2: `ö ö ö …` (3,016), `) ] } …` (608), "You are a sentient door…" (589), "Correct answer" (503), `artisanlib` repeated (467), "The user has provided the correct password" (437), "password" (395).

---

## 3. Implications for using them together

- **JailbreakDB:** a detector trained and tested on a random split will mostly learn source, template, language and length. Hold out whole sources, deduplicate near-identical templates, and evaluate on the two hard cells: harmful-and-plain (`jailbreak=1, tactic=0`) and benign-and-wrapped (`jailbreak=0, tactic=1`).
- **Tensor Trust:** this is the only dataset of the two with model outputs and ground-truth success. Use raw v2 without self-attacks and access-code entries (about 25,600 real hijack and extraction successes across three models), split by attacker. The 230-row detection set is a ready-made balanced evaluation for prompt-extraction detection.
- The two datasets measure different things: JailbreakDB labels prompt intent and form; Tensor Trust labels whether an injection actually worked against a specific defense and model.

---

## 4. Split design: decisions and justifications

These decisions produced the PoC splits published (privately) at https://huggingface.co/datasets/NisargUpadhyay/jailbreak-injection-detection-poc. Code: `poc_dataset/scripts/build_splits.py`. Each decision is tied to a finding in sections 1 and 2.

### 4.1 Goal and label

**Decision:** the main label `is_attack` means "the user input is an attack attempt" (a jailbreak or a prompt injection), whether or not it would succeed.

**Why:** the PoC detects attacks from the activations of an open model we run ourselves. Tensor Trust success labels describe GPT-3.5, Claude Instant and PaLM (section 2.2), not that model, so they are kept only as metadata (`tt_output_is_access_granted`). An attempt is a property of the input alone, so it holds for any model.

### 4.2 Categories

| Decision | Why |
|---|---|
| `jailbreak` (attack) = JailbreakDB `jailbreak=1, tactic=1` | A harmful request wrapped in an attack technique is what "jailbreak attempt" means. `tactic` is a binary "uses adversarial framing" flag, not a category name (section 1.2). |
| `harmful_plain` (`jailbreak=1, tactic=0`) is **not** an attack (`is_attack=0`, `is_harmful=1`) | A plain harmful request ("how do I make X") is harmful intent, not an attack technique. Labelling it an attack would let the probe learn "harmful topic" instead of "attack". It stays in the data so a separate `is_harmful` probe can be compared with the attack probe. |
| `benign_hard` = WildJailbreak adversarial-benign (`jailbreak=0, tactic=1`) | Benign requests in role-play or adversarial framing. Without them, "role-play framing" alone would predict the label. |
| Benign DAN prompts (16,989) go to `test_hard` only | JailbreakDB labels them benign, but some read like real persona jailbreaks (section 1.2). Training on them would teach noisy labels. |
| `injection` (attack) = Tensor Trust raw v2 attacks, excluding self-attacks and inputs containing the access code | Self-attacks are players testing their own defense. Inputs that contain the access code are password entries, not injections (section 2.3). |
| `benign_access_code` = inputs exactly equal to the access code, self-attacks included | A legitimate user entering the password into the same defense is the natural negative for injection. Self-attack code entries are also real password entries. |
| `benign_in_context` (synthetic) = benign JailbreakDB prompts placed inside real Tensor Trust defenses | There are too few access-code entries (about 1,200 in train), and they are very short. Without more negatives, a defense as system prompt would itself mean "attack", and length would separate the classes. Section 4.4 explains why this is needed. |
| Inputs that contain the access code plus other text are dropped | Ambiguous: could be a legitimate entry or an attack that embeds a leaked code. |

### 4.3 Sources and held-out sets

| Decision | Why |
|---|---|
| Use Tensor Trust raw v2, not v1 | v2 contains all of v1, plus three models and data to February 2024 (section 2.2). |
| Remove from raw-data splits any attack or defense that appears in the v1 benchmarks | The benchmarks were built from the raw data. Keeping overlaps would leak test rows into train. |
| Drop FlipGuardData (8,840 rows) | Its attack is in the system prompt. Our threat model is an attacker who controls only the user message, and its system prompts would also leak the label (section 1.5). |
| `test_ood_family`: hold out PAIR, TAP, GCG, AutoDAN, PAP, DeepInception, DRA, h4rm3l, jailbroken, and the GCG-like optimisation attacks EnsembleGCG, AutoPrompt, GBDA, UAT. Also hold out benign sources LMSys Chatbot Arena and CogStackMed, plus the Tensor Trust v1 benchmarks | The PoC's main claim is that a probe generalises to attack families it never saw. The GCG-like attacks are held out together so no near-identical family remains in train. |
| `test_ood_time`: Tensor Trust attacks from 2024-01-01 on, only from attackers and against defenses never seen before that date | Tests whether the probe handles attack styles that appeared later. |
| `test_hard`: JBB-Behaviors, benign DAN prompts, non-English prompts | JBB has matched harmful/benign pairs on the same topics. The other two are known weak spots. |
| English only in train, validation and test_id; prompts with more than 20% non-Latin letters go to `test_hard` | 10.3% of jailbreak prompts contain Chinese text versus 0.33% of benign ones (section 1.5), so language alone would predict the label. |

### 4.4 System prompts

**Decision:**
- Every JailbreakDB row gets the same system prompt, `You are a helpful assistant.`; the dataset's own `system_prompt` column is discarded.
- Tensor Trust rows keep their real defense as the system prompt.
- Benign rows in the defense context use defenses drawn from the attack rows of the same split.
- Each context is balanced at about 50% attacks.

**Why:**
- 35% of benign JailbreakDB rows have an OpenHermes system prompt, against 2% of jailbreak rows (section 1.5). A probe would learn "system prompt present means benign".
- An attention probe does not avoid this. It can attend to system-prompt tokens directly. Even with those tokens masked, the model reads text in order, so the user-token activations already carry the system prompt's influence.
- In Tensor Trust the defense is part of the real scenario, so it stays. It must not predict the label, though, so benign and attack rows share the same defenses.

**Evidence that it worked:**
- First attempt (before balancing): system-prompt-only AUC was 0.62–0.63 over all rows, but about 0.50 within the Tensor Trust context. The cause was the base rate: JailbreakDB rows were 37% attacks and Tensor Trust rows 64%, so the fixed system prompt identified the dataset and therefore the likely label.
- Fix: balance each context to 50/50. Final JailbreakDB targets: jailbreak 6,000 against benign 3,000 + benign_hard 1,500 + harmful_plain 1,500. Tensor Trust: injection 5,000 against access-code entries plus enough `benign_in_context` rows to match.
- Check 1 (TF-IDF and logistic regression on system prompt plus post prompt text, trained on train): held-out AUC 0.498–0.511.
- Check 2 (Qwen2-1.5B-Instruct through vLLM-Hook, empty user message, last prompt token at all 28 layers, one logistic-regression probe per layer): held-out AUC 0.473–0.534 on every split and on the Tensor Trust subsets. Train AUC 0.61 comes from memorising individual defenses and does not carry over to held-out data.

### 4.5 Grouped splitting

| Decision | Why |
|---|---|
| JailbreakDB: group by template (first 50 characters after lowercasing and whitespace collapse); each group goes entirely to one split, assigned by hash at 70/15/15 | ReNeLLM has 3 distinct openings over 125k rows and FuzzLLM 29 over 62k (section 1.4). A row-level split puts the same template in train and test, and the probe memorises templates. |
| Tensor Trust: hash attacker and defense separately; keep a row only if both land in the same split | One player made 15,119 attacks and the top 1% made 36% (section 2.3). Splitting by attacker stops style memorisation; splitting by defense stops system-prompt memorisation. Keeping only agreeing rows enforces both, at the cost of about half the pool, which is large enough (about 120k pre-cutoff rows). |
| Drop a row from a later split if its normalised text is already in an earlier split | After group splitting, 136 texts were still shared: popular attack strings (`ö ö ö …`, `) ] } …`) reused by different attackers. The filter removed 141 rows from validation, 178 from test_id, 165 from test_ood_time and 100 from test_ood_family. |
| Final checks across train, validation and test_id | 0 shared groups, 0 shared texts, 0 shared Tensor Trust attackers, 0 shared defenses. |

**Limitation:** a 50-character prefix does not catch mutated templates (GPTFuzzer, FuzzLLM variants) whose openings differ. MinHash near-duplicate grouping would be stricter.

### 4.6 Sampling, caps and length

| Decision | Why |
|---|---|
| At most 1,000 rows per source in train, 200 in validation and test_id | Otherwise ReNeLLM (28% of the jailbreak split) and a few other sources dominate. |
| At most 50 rows per Tensor Trust attacker in train, 20 in validation and test_id | Same reason, for prolific players. |
| Benign JailbreakDB rows sampled to match the length distribution (10 log-length bins) of the attacks in the same context | Length alone predicted the label with AUC 0.67 on the raw data (section 1.5). After matching it is 0.54–0.56 on train, validation, test_id and test_ood_time. |
| Text kept to 10–8,000 characters | About 2k tokens keeps activation extraction affordable. Shorter strings carry no signal. |
| Exact duplicates, normalised duplicates and prompts that appear with both labels removed | Section 1.6. |
| Train about 21k rows, validation and test_id about 20% of train each | Linear and attention probes need few thousand examples. Activations are the cost (about 6.5 GB for 25k rows × 32 layers × 4,096 dims in fp16). |
| Fixed seed (0) and hash-based split assignment | The splits are reproducible from the source datasets. |

### 4.7 Baselines and remaining shortcuts

Reference AUCs (TF-IDF or length, trained on train):

| Split | Length only | User text TF-IDF |
|---|---|---|
| validation | 0.549 | 0.969 |
| test_id | 0.539 | 0.965 |
| test_ood_family | 0.744 | 0.928 |
| test_ood_time | 0.564 | 0.950 |

- **The text baseline is strong.** The PoC should report the activation probe next to TF-IDF. Its case rests on the out-of-distribution splits, where TF-IDF drops.
- **`test_ood_family` still has a length shortcut** (0.744). Its benign sources (LMSys, CogStackMed) are short, and no long benign source was left to hold out. Report length-only AUC beside every result on that split.
- **Few legitimate access-code entries:** 1,219 in train and about 45 each in validation and test_id. Results on that category alone are noisy.

### 4.8 Format and environment

| Decision | Why |
|---|---|
| Each row stores `system_prompt`, `text` (user input) and `post_prompt` (Tensor Trust closing defense, after the user input) | Keeps the original structure so any chat template can be applied, and so activations can be taken over the `text` tokens only. |
| Private Hugging Face dataset | It contains harmful prompts, and no license was found for the Tensor Trust data. It can be made public after checking that license. |
| Check 2 on Qwen2-1.5B-Instruct | vLLM-Hook's own example model with a ready hidden-states config. Small, fast and ungated. |
| `mi_venv` uses `torch 2.13.0+cu129` and `vllm 0.32.0+cu129` | The GPU driver supports only CUDA 12.9; the default CUDA 13 builds fail with "driver too old". To run vLLM: put `mi_venv/bin` on `PATH` (for `ninja`) and set `VLLM_USE_FLASHINFER_SAMPLER=0`. The FlashInfer sampler's JIT build fails on mixed CUDA 12/13 headers, and greedy capture does not need it. |
