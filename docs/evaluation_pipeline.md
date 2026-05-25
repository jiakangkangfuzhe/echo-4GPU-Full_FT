# Evaluation Pipeline Notes

This note describes common evaluation issues observed during LLM fine-tuning experiments.

## Common Problems

- inconsistent prompt templates between baseline and Echo runs
- answer extraction rule mismatch
- sequence truncation causing the final answer to be missing from supervision
- different generation length or decoding settings
- missing raw output records, making manual inspection difficult

## Recommended Practice

- Save raw model responses and extracted predictions.
- Use the same prompt template across baseline and Echo experiments.
- Check whether the supervised answer span is truncated during tokenization.
- Compare sample-level results when aggregate accuracy changes unexpectedly.
- Report both overall accuracy and representative failure cases.

## Debugging Checklist

- Verify dataset split.
- Verify prompt format.
- Verify answer extraction regex.
- Verify max input length and max generation length.
- Verify whether labels contain enough supervised tokens.
