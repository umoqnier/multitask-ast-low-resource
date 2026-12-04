# Implementation Review and Recommended Fixes 

## Nahuatl ASR and Multitask AST with NVIDIA NeMo 

Files reviewed 

scripts/train_nemo_multitask.py 
configs/nemo/asr_nah.yaml 
data/datamodule.py 
data/dataset.py 
data/processors.py 
train_azz_asr.log 

 
Purpose 

This document consolidates the implementation bugs, configuration problems, data risks, validation requirements, and recommended experiments found in the Nahuatl ASR and multitask AST pipeline. The experiment uses approximately 5 to 5.5 hours of audio. The poor results are not explained only by the amount of data. The logs show autoregressive decoder collapse, repeated special tokens, unreliable end-of-sequence behavior, and inconsistencies in language metadata, tokenizer construction, training configuration, and dataset validation. 

 
## 1. Main problems 

1. Nahuatl ASR examples are incorrectly labeled as Spanish. 

2. Nahuatl-to-Spanish AST examples are incorrectly labeled as English-to-Spanish. 

3. Prompt tokens are included in the training loss. 

4. A 2,000-unit SentencePiece vocabulary is too large for about five hours of speech. 

5. A roughly 25 million parameter autoregressive encoder-decoder is trained from scratch. 

6. The decoder repeatedly generates language and control tokens. 

7. End-of-sequence generation is not learned or not enforced correctly. 

8. Special tokens appear in WER calculation. 

9. Existing tokenizers can be reused even when vocabulary size changes. 

10. Existing checkpoints can be resumed by an incompatible experiment. 

11. Scheduler step estimation ignores gradient accumulation. 

12. The code may silently select the wrong audio when duplicate basenames exist. 

13. Empty transcripts and translations are not rejected early. 

14. Fault-tolerant audio loading may conceal broken examples. 

15. Translated recordings are not fully reused for ASR. 

16. The pipeline lacks sufficient preflight validation. 

17. The experiment is named FastConformer even though the YAML instantiates ConformerEncoder. 

18. The Transformer decoder factory may be incompatible with Hydra instantiation. 

19. Text normalization may delete linguistically meaningful symbols. 

20. Dataset splitting and file resolution depend too heavily on audio basenames. 

 

2. Evidence of decoder collapse 

The logs show hypotheses dominated by repeated control tokens such as <|nopnc|> and <|azz|>. Some outputs repeat one lexical fragment many times. Short references produce very long hypotheses. This is not ordinary high WER from limited data. It indicates that the autoregressive decoder learned a low-cost pattern based on constant prompt tokens instead of the acoustic-to-text mapping. 

 

Possible causes include an absent or incorrect EOS token, overlapping BOS/EOS/PAD/control IDs, incorrect label shifting, failure to stop generation at EOS, excessive maximum generation length, unmasked prompt loss, and unrestricted regeneration of prompt-only tokens. 

 

3. Critical bug: Nahuatl ASR is labeled as Spanish 

Current incorrect metadata: 

source_lang: es 

target_lang: es 

 

Correct metadata for Nahuatl ASR: 

source_lang: azz 

target_lang: azz 

task: asr 

pnc: no 

 

This is critical because the datamodule configures Lhotse with target_lang as the language field. Incorrect target_lang can select the Spanish tokenizer or construct a Spanish prompt for a Nahuatl transcript. 

 

Recommended ASR entry: 

entry = { 

    "audio_filepath": str(chunk_path.absolute()), 

    "duration": seg["duration"], 

    "text": normalize_text(seg["transcription"]), 

    "transcription": normalize_text(seg["transcription"]), 

    "has_translation": False, 

    "source_lang": "azz", 

    "target_lang": "azz", 

    "task": "asr", 

    "pnc": "no", 

} 

 

4. Critical bug: Nahuatl AST is labeled as English-to-Spanish 

Current incorrect metadata: 

source_lang: en 

target_lang: es 

 

Correct metadata for Nahuatl-to-Spanish AST: 

source_lang: azz 

target_lang: es 

task: ast 

pnc: no 

 

Recommended AST entry: 

entry = { 

    "audio_filepath": str(chunk_path.absolute()), 

    "duration": seg["duration"], 

    "text": normalize_text(seg["translation"]), 

    "transcription": normalize_text(seg["transcription"]), 

    "has_translation": True, 

    "source_lang": "azz", 

    "target_lang": "es", 

    "task": "ast", 

    "pnc": "no", 

} 

 

Check the Mapugungun and Quechua processors for the same error pattern. 

 

5. Critical configuration problem: prompt tokens are included in the loss 

Current YAML: 

use_loss_mask_for_prompt: false 

 

Required YAML: 

use_loss_mask_for_prompt: true 

 

Prompt tokens such as <|azz|>, <|transcribe|>, and <|nopnc|> occur in almost every example. They are easier to predict than the transcript. On a small dataset, the decoder can reduce loss by memorizing prompt positions. Mask prompt positions so they provide context without dominating the cross-entropy objective. 

 

6. Critical tokenizer problem: vocabulary is too large 

Current default: 

@click.option("--vocab-size", type=int, default=2000) 

 

Recommended first BPE size: 256. 

Reasonable experiments: character-level, 128 BPE, 256 BPE, and at most 512 BPE for this dataset. 

 

Required default change: 

@click.option("--vocab-size", type=int, default=256) 

 

7. Changing vocabulary size may not rebuild the tokenizer 

The script reuses a language tokenizer whenever tokenizer.model exists. Therefore --vocab-size 256 may silently reuse the old 2,000-unit tokenizer. 

 

Use a configuration-specific path: 

tokenizer_root = tokenizer_root or os.path.join( 

    "tokenizers", 

    language_mode, 

    task, 

    f"bpe_{vocab_size}", 

) 

 

Example path: 

tokenizers/azz/asr/bpe_256/ 

 

Move the old tokenizer before a clean run: 

mv tokenizers/azz tokenizers/azz_vocab2000_backup 

 

8. Special-token tokenizer can become inconsistent 

The special tokenizer is rebuilt while language tokenizers may be reused. This can combine new special-token IDs with stale language tokenizers. 

 

Write tokenizer_metadata.json containing language_mode, task, vocab_size, languages, and special tokens. Validate this metadata before reuse. Stop with an explicit error when it does not match the requested experiment. 

 

9. Model architecture is too difficult for the data size 

The current configuration uses a 12-layer Conformer encoder with d_model 256, a four-layer Transformer decoder, approximately 25 million trainable parameters, approximately 2,011 output classes, and no pretrained acoustic encoder. 

 

Recommended first baseline: 

1. Monolingual Nahuatl ASR. 

2. Conformer CTC or FastConformer CTC. 

3. Character tokenizer or 128 to 256 BPE units. 

4. No language, task, or punctuation prompts. 

5. Greedy CTC decoding. 

 

Recommended long-term strategy: 

1. Load a compatible multilingual pretrained NeMo acoustic encoder. 

2. Replace or adapt the tokenizer and output layer. 

3. Freeze most encoder layers for 500 to 1,000 optimizer steps. 

4. Train the new output head. 

5. Gradually unfreeze the encoder. 

6. Use about 1e-5 to 5e-5 for pretrained layers. 

7. Use about 1e-4 to 1e-3 for the new head or decoder. 

 

10. Incorrect model naming 

The experiment name contains fastconformer_aed, but the YAML target is nemo.collections.asr.modules.ConformerEncoder. 

 

Either rename it to conformer_aed or replace the encoder with a supported FastConformer configuration from the installed NeMo version. 

 

11. Transformer decoder factory and Hydra compatibility 

The YAML uses nemo.collections.asr.modules.transformer.get_nemo_transformer as _target_. The log reports that the resolved object is a function rather than a class. 

 

Use the decoder configuration supplied by the exact installed NeMo revision. Record nemo, torch, and lightning versions at startup. Do not mix YAML from a recent NeMo repository with an older installed package. 

 

12. Decoder generation permits pathological repetition 

Current decoding permits max_generation_delta: 50. With beam_size: 1 this is greedy autoregressive decoding and can continue far beyond the expected output when EOS is not learned. 

 

Temporary debugging configuration: 

decoding: 

  strategy: beam 

  return_best_hypothesis: true 

  beam: 

    beam_size: 1 

    len_pen: 0.0 

    max_generation_delta: 10 

 

This only limits failure length. It does not fix EOS. 

 

13. Validate special-token IDs 

Print and validate PAD, BOS, EOS, azz, transcribe, translate, and nopnc IDs. 

 

Required invariants: 

1. All IDs exist. 

2. All IDs are distinct where appropriate. 

3. Ignore index equals PAD. 

4. EOS occurs exactly once in each answer. 

5. Padding begins only after EOS. 

6. BOS is not scored as a lexical target. 

7. Language and task tokens do not overlap with BOS, EOS, or PAD. 

 

14. Validate prompt and target construction 

Print at least three real examples from the first training batch. For each example print prompt IDs, answer IDs, full prompted sequence IDs, prompt text, answer text, and full text. 

 

Expected structure: 

Prompt contains one start token, one language token, one task token, and one punctuation-control token. 

Answer contains Nahuatl lexical tokens followed by EOS. 

The full sequence contains the prompt once and the answer once. 

 

The sequence must not already contain repeated <|azz|> or <|nopnc|> tokens before it enters the model. 

 

15. Add dataset invariants 

For every formatted example assert that context is nonempty, answer is nonempty, and full input contains more than the prompt. After confirming NeMo formatter behavior, assert that the beginning of full input matches the prompt. 

 

16. Do not shift labels twice 

The dataset returns transcript, prompt, and prompted_transcript. EncDecMultiTaskModel is expected to perform decoder-input and label shifting internally. Do not add another shift without inspecting the installed model's training_step and loss path. 

 

17. WER must exclude control tokens 

Remove BOS, EOS, PAD, language, task, and punctuation-control tokens by token ID before detokenizing the hypothesis. Filtering by ID is safer than filtering strings. 

 

Report both WER and CER. CER is useful for morphologically complex and low-resource languages, but it should not replace WER. 

 

18. EOS must stop generation 

Generation must stop immediately when EOS is predicted. After the fixed prompt, block BOS, PAD, language, task, and punctuation-control tokens from being generated again unless the official NeMo decoder already enforces this. 

 

A maximum output length is only a safety bound. It must not replace correct EOS handling. 

 

19. Scheduler estimation ignores gradient accumulation 

The script estimates microbatches per epoch but uses that count as optimizer steps even though accumulate_grad_batches is 4. 

 

Correct calculation: 

microbatches_per_epoch = ceil(train_duration / batch_duration) 

optimizer_steps_per_epoch = ceil(microbatches_per_epoch / accumulate_grad_batches) 

warmup_steps = max(1, int(0.05 * max_epochs * optimizer_steps_per_epoch)) 

 

Use the same accumulate_grad_batches variable in the Trainer. 

 

20. Checkpoint collisions can resume the wrong experiment 

A shared models_dir/last.ckpt can be reused across languages, tasks, vocabulary sizes, architectures, and data revisions. 

 

Use an experiment-specific directory such as: 

conformer_aed_azz_asr_bpe256/last.ckpt 

 

For the next diagnostic run, disable resume. 

 

21. Translated recordings should also be used for ASR 

Any translated segment with a valid Nahuatl transcription can create an ASR example. 

 

Correct policy: 

ASR uses transcription-only recordings and translated recordings with Nahuatl transcription. 

AST uses segments with valid Spanish translation. 

Multitask creates one ASR and one AST example for translated segments, plus one ASR example for transcription-only segments. 

 

22. Incorrect translation-filter fallback 

The existing `or results` fallback can return translated segments when untranslated segments were requested. 

 

Remove the fallback. If translated recordings should contribute to ASR, implement that explicitly rather than through hidden behavior. 

 

23. Audio basenames are not safe identifiers 

Grouping and resolving recordings by basename can associate a transcript with the wrong audio when two directories contain the same filename. 

 

Resolve the exact absolute audio path once, store it in every segment, and group by resolved path. If multiple files match a basename, raise an error instead of choosing the first. 

 

24. Prevent recording and speaker leakage 

Do not split chunks from the same original recording across train, validation, and test. Prefer grouping by speaker ID, then session or recording ID, then resolved source path or EAF document. 

 

Assert that recording and speaker sets are disjoint between all splits. 

 

25. Reject empty transcripts and translations 

Normalize text, then skip examples whose text becomes empty. Log the audio file, start time, end time, and annotation ID. Empty targets encourage the model to output only prompt and EOS tokens. 

 

26. Validate timestamps 

Every segment must satisfy start >= 0, end > start, duration > 0, and end <= source audio duration within a small rounding tolerance such as 0.05 seconds. 

 

27. Validate extracted chunk duration 

Measure the real chunk duration after extraction. Compare it with end - start. Flag mismatches greater than about 0.10 seconds. Large mismatches may indicate incorrect time units, wrong source audio, extraction failure, truncation, or resampling problems. 

 

28. Fault-tolerant loading can hide data failures 

Use AudioSamples(fault_tolerant=False) during debugging and the small overfit test. Restore fault tolerance only after all manifests pass validation and a full loader epoch completes successfully. 

 

29. Text normalization may remove meaningful Nahuatl symbols 

Removing all ASCII punctuation also removes apostrophes and hyphens. In some Nahuatl orthographies, an apostrophe or saltillo may represent a phonological distinction. 

 

Count all non-alphanumeric symbols in the raw corpus before deleting them. Use an explicit allow list based on the actual variety and transcription convention. 

 

30. Normalize Unicode consistently 

Apply Unicode NFC normalization before tokenizer training, manifest generation, reference scoring, and hypothesis scoring. This prevents visually identical characters from being represented by different code-point sequences. 

 

31. Validate tokenizer round trips 

For representative Nahuatl sentences, verify normalized text -> azz token IDs -> equivalent normalized text. Confirm that Nahuatl lexical tokens do not map into the special-token vocabulary. 

 

32. Validate token frequency and unknown tokens 

Measure vocabulary coverage, unknown-token rate, token frequencies, single-occurrence tokens, average target length, and maximum target length. 

 

Expected behavior: 

UNK rate should be approximately zero for training text. 

A large number of single-occurrence subwords suggests that the vocabulary is too large. 

Very long tokenized targets should be inspected for segmentation or annotation problems. 

 

33. Bucket boundaries should match the data 

The fixed duration bins up to 40 seconds may be unsuitable for a five-hour corpus. Calculate train-duration percentiles such as 0, 10, 25, 50, 75, 90, 95, 99, and 100. Derive bucket boundaries from the measured distribution. 

 

34. Add preflight manifest validation 

For every entry verify that audio exists, can be decoded, has positive duration, approximately matches real duration, has nonempty text, uses a valid task and language pair, uses a valid punctuation mode, can be tokenized, and has a reasonable target length. 

 

35. Log dataset statistics 

Before training log number of recordings, segments, speakers, total hours, duration distribution, ASR example count, AST example count, removed empty targets, missing audio count, ambiguous audio matches, character inventory, tokenizer size, average target length, and maximum target length. 

 

36. One-batch overfit test is mandatory 

Use 8 to 16 utterances, ASR only, one language, no augmentation, FP32, no shuffling, strict loading, no checkpoint resume, prompt masking enabled, and greedy decoding. 

 

Success requires training loss near zero, training WER and CER near zero, correct EOS, no repeated control tokens, and accurate reconstruction of the training references. 

 

If the model cannot memorize 8 examples, do not tune beam size, model depth, augmentation, regularization, or long schedules. Fix the pipeline first. 

 

37. Add an explicit debug-overfit mode 

Add a command-line flag that limits training to 8 examples, sets accumulation to 1, disables augmentation and resume, uses FP32, disables fault tolerance and shuffling, prints all prompt/answer sequences, and decodes predictions every 20 to 50 optimizer steps. 

 

38. Establish a CTC baseline 

Recommended baseline: 

Architecture: Conformer CTC or FastConformer CTC. 

Vocabulary: characters or 128 to 256 BPE units. 

Decoder: greedy CTC. 

Task: monolingual Nahuatl ASR. 

Prompt tokens: none. 

Initial augmentation: none until overfit passes. 

 

Learning-rate sweep from scratch: 3e-4, 1e-3, and 3e-3. A practical first value is 1e-3. For pretrained layers, begin around 1e-5 to 5e-5. 

 

39. Use optimizer steps or calculate them correctly 

Epoch counts can be misleading on a small corpus. Report microbatches per epoch, optimizer steps per epoch, total optimizer steps, and warmup steps. Prefer max_steps where supported. 

 

Reasonable diagnostic ranges: 

500 to 2,000 optimizer steps for a diagnostic run. 

5,000 to 15,000 for a small full run. 

15,000 to 30,000 for an extended experiment, depending on validation behavior. 

 

40. Add SpecAugment gradually 

First pass the small overfit test without augmentation. Then train a full no-augmentation baseline. Only afterward add conservative time masking and frequency masking and compare validation WER and CER. 

 

41. Normalize references and hypotheses identically 

Apply the same NFC normalization, casing policy, punctuation policy, whitespace normalization, and special-token removal to references and hypotheses. Do not remove apostrophes or other symbols until confirming that they are not orthographic. 

 

42. Report character error rate 

Report CER together with WER. CER can reveal partial acoustic learning when word-level scores remain poor because of morphology or spelling variation. 

 

43. Manually audit the corpus 

Listen to and inspect at least 50 random examples from each split. Check audio-transcript alignment, language, truncated words, annotation noise, speaker overlap, silence, incorrect chunk boundaries, wrong recording selection, empty speech, code-switching, Spanish-only utterances, overlap, and background noise. 

 

44. Flag very short and very long segments 

Starting thresholds can be 0.3 to 0.5 seconds minimum and 20 to 30 seconds maximum, subject to corpus inspection. Also inspect characters per second and tokens per second. Extreme values often reveal alignment errors. 

 

45. Preserve source metadata 

Each generated entry should retain source EAF path, source audio path, recording ID, speaker ID, annotation ID, start time, and end time. This makes every training example traceable to its source. 

 

46. Make preprocessing deterministic 

Sort EAF files and audio search results. Set Python, NumPy, PyTorch, CUDA, and Lightning seeds. Use seed_everything with workers enabled when available. 

 

47. Save the resolved configuration 

Before training, save the fully resolved OmegaConf YAML in the experiment directory. Also save tokenizer metadata, manifest checksums, Git commit, package versions, random seed, and command-line arguments. 

 

48. Corrected YAML fragment 

model: 

  use_loss_mask_for_prompt: true 

  prompt_format: canary 

  prompt_defaults: null 

  decoding: 

    strategy: beam 

    return_best_hypothesis: true 

    beam: 

      beam_size: 1 

      len_pen: 0.0 

      max_generation_delta: 10 

 

The decoder target must be updated to match the exact installed NeMo version. 

 

49. Corrected tokenizer path 

tokenizer_root = tokenizer_root or os.path.join( 

    "tokenizers", 

    language_mode, 

    task, 

    f"bpe_{vocab_size}", 

) 

 

50. Corrected checkpoint path 

exp_name = f"conformer_aed_{language_mode}_{task}_bpe{vocab_size}" 

run_dir = os.path.join(models_dir, exp_name) 

os.makedirs(run_dir, exist_ok=True) 

last_ckpt = os.path.join(run_dir, "last.ckpt") 

 

51. Recommended clean rerun 

Do not reuse the old checkpoint, old 2,000-unit tokenizer, manifests created with incorrect language metadata, or audio chunks that may reference the wrong source recording. 

 

Example command: 

python scripts/train_nemo_multitask.py \ 

  --task asr \ 

  --language-mode azz \ 

  --config configs/nemo/asr_nah.yaml \ 

  --vocab-size 256 \ 

  --max-epochs 100 \ 

  --lr 3e-4 \ 

  --batch-duration 60 \ 

  --no-resume 

 

Before running verify: 

source_lang = azz 

target_lang = azz 

task = asr 

use_loss_mask_for_prompt = true 

vocab_size = 256 

checkpoint resume = false 

 

52. Recommended experiment sequence 

Experiment 0: preprocessing validation. Verify audio, timestamps, language metadata, nonempty targets, split isolation, and tokenizer round trip. 

 

Experiment 1: 8-example overfit. Use ASR only, no augmentation, no resume, FP32, strict loading, prompt masking, and 128 or 256 BPE. Require WER and CER near zero. 

 

Experiment 2: monolingual CTC baseline. Use all valid Nahuatl ASR data, Conformer CTC or FastConformer CTC, greedy decoding, and no prompts. 

 

Experiment 3: pretrained encoder fine-tuning. Use a compatible multilingual acoustic encoder, a new Nahuatl tokenizer and head, initial freezing, gradual unfreezing, and a smaller encoder learning rate. 

 

Experiment 4: monolingual AED. Use Nahuatl ASR only with verified prompt formatting, prompt masking, EOS handling, and restricted control-token generation. 

 

Experiment 5: multitask ASR and AST. Proceed only after monolingual ASR and prompted AED work. Create both ASR and AST examples from translated segments and ASR examples from transcription-only segments. Balance task sampling. 

 

53. Prioritized checklist 

Priority 0, blocking bugs 

[ ] Change Nahuatl ASR source_lang to azz. 

[ ] Change Nahuatl ASR target_lang to azz. 

[ ] Change Nahuatl AST source_lang to azz. 

[ ] Keep Nahuatl AST target_lang as es. 

[ ] Set use_loss_mask_for_prompt to true. 

[ ] Rebuild manifests. 

[ ] Rebuild the tokenizer at 128 or 256 units. 

[ ] Prevent incompatible checkpoint resume. 

[ ] Resolve the NeMo Transformer factory error. 

[ ] Print and inspect formatted minibatches. 

 

Priority 1, data integrity 

[ ] Reject empty transcripts and translations. 

[ ] Reject invalid timestamps. 

[ ] Verify extracted chunk durations. 

[ ] Resolve exact audio paths. 

[ ] Fail on duplicate basenames. 

[ ] Group splits by recording or speaker. 

[ ] Assert no split leakage. 

[ ] Disable fault-tolerant loading during debugging. 

[ ] Preserve source metadata. 

 

Priority 2, tokenizer and decoding 

[ ] Apply Unicode NFC. 

[ ] Verify tokenizer round trips. 

[ ] Verify special-token IDs. 

[ ] Verify EOS exactly once. 

[ ] Stop generation at EOS. 

[ ] Prevent prompt-token regeneration. 

[ ] Remove special tokens before WER. 

[ ] Report CER with WER. 

[ ] Reduce max_generation_delta during debugging. 

 

Priority 3, training design 

[ ] Correct scheduler steps for gradient accumulation. 

[ ] Run an 8-example overfit test. 

[ ] Establish a CTC baseline. 

[ ] Prefer a pretrained acoustic encoder. 

[ ] Add SpecAugment only after the baseline works. 

[ ] Use optimizer steps or calculate them explicitly. 

[ ] Save resolved configuration and version metadata. 

[ ] Use experiment-specific output directories. 

 

Priority 4, multitask AST 

[ ] Use translated recordings for both ASR and AST. 

[ ] Use transcription-only recordings for ASR. 

[ ] Validate task-specific prompts. 

[ ] Balance ASR and AST sampling. 

[ ] Confirm source and target tokenizer selection. 

[ ] Evaluate ASR and AST separately. 

[ ] Do not add multitask complexity until monolingual ASR works. 

 

54. Final diagnosis 

The failed run should not be interpreted as evidence that about five hours of Nahuatl speech is insufficient for ASR. 

 

The run combines incorrect language metadata, constant prompt tokens in every example, unmasked prompt loss, an oversized vocabulary, a randomly initialized autoregressive model, unreliable EOS behavior, special tokens in evaluation, possible stale tokenizer and checkpoint reuse, and hidden data failures. 

 

The immediate objective is to prove that the pipeline can memorize 8 correctly constructed Nahuatl examples. After that, establish a monolingual CTC baseline. Only then reintroduce prompted AED and multitask Nahuatl-to-Spanish AST.
