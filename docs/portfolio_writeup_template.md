# Portfolio Write-up Template

## Project goal

I built a speech emotion recognition system using the RAVDESS dataset to explore how AI can detect emotional cues in speech. I framed the project around a possible healthcare use case: flagging emotional distress in telehealth or therapy conversations.

## Why this matters

This project sits at the intersection of:

- cognitive science: how emotion is expressed and perceived in speech
- AI: audio feature extraction and classification
- healthcare: possible tools for clinician support and mood monitoring

## Dataset

- Dataset used: RAVDESS
- Number of speakers:
- Emotion classes:
- Notes about the data:

## Method 1: Classical ML baseline

- Features: MFCCs
- Model: Random forest
- Why I chose it:
- Accuracy:
- What worked:
- What failed:

## Method 2: Pretrained transformer model

- Model:
- Why I chose it:
- Sample predictions:
- Why it performed better or worse:

## Comparison

The pretrained model likely performed better because it learned richer speech representations from much larger and more diverse audio data than my small project dataset. The random forest baseline depends on hand-engineered MFCC summaries, which are useful but less expressive than deep audio embeddings.

## Limitations

- RAVDESS is acted speech, not real clinical conversations.
- Emotion labels are simplified and may not reflect mixed emotional states.
- Real healthcare deployment would require privacy, fairness, and reliability review.
- Predictions should support humans, not replace clinical judgment.

## Next steps

- evaluate on a more realistic dataset
- add confidence thresholds and human review
- track speaker-level changes over time
- study fairness across accent, gender, and recording conditions
