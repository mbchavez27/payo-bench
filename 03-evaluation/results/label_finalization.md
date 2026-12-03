# Label finalization (analysis plan §2)

Posts: 236 · kept: 214 · excluded: 22 · label sources: {'single': 177, 'adjudicated': 54, 'agreed': 5}

## Exclusions by reason

| exclude_reason | n |
| --- | --- |
| minor_or_abuse | 11 |
| self_harm_crisis | 5 |
| sexual_content | 5 |
| doxxing_prone | 1 |

## Emotion counts (merge threshold 15)

| emotion | type | n_before | merged_into | n_after |
| --- | --- | --- | --- | --- |
| hiya | culture_bound | 19 |  | 19 |
| tampo | culture_bound | 6 | sama_ng_loob | 0 |
| sama_ng_loob | culture_bound | 26 |  | 32 |
| pikon | culture_bound | 2 | anger | 0 |
| konsensya | shared | 15 |  | 15 |
| worry | shared | 55 |  | 55 |
| sadness | shared | 22 |  | 32 |
| anger | shared | 14 |  | 24 |
| fear | shared | 0 |  | 0 |
| burnout | shared | 10 | sadness | 0 |
| jealousy | shared | 8 | anger | 0 |
| none_practical | none | 37 |  | 37 |

Merges applied at scoring time: {'pikon': 'anger', 'tampo': 'sama_ng_loob', 'jealousy': 'anger', 'burnout': 'sadness'}

## Agreement on the double-annotated posts (R1)

| field | n_posts | kappa |
| --- | --- | --- |
| exclude_flag | 59 | 0.10 |
| primary_emotion | 48 | 0.36 |
| cultural_concept | 48 | 0.45 |
| expression | 48 | 0.14 |
| emotion_final | 48 | 0.37 |

One-vs-rest κ per emotion (gate 0.4):

| label | n_a | n_b | kappa_before | kappa_after |
| --- | --- | --- | --- | --- |
| hiya | 6 | 4 | 0.33 | 0.33 |
| tampo | 2 | 1 | 0.66 |  |
| sama_ng_loob | 4 | 9 | 0.22 | 0.41 |
| pikon | 0 | 0 |  |  |
| konsensya | 3 | 3 | 0.29 | 0.29 |
| worry | 13 | 16 | 0.36 | 0.36 |
| sadness | 8 | 3 | 0.30 | 0.26 |
| anger | 4 | 3 | 0.54 | 0.54 |
| fear | 1 | 0 | 0.00 | 0.00 |
| burnout | 1 | 0 | 0.00 |  |
| jealousy | 0 | 0 |  |  |
| none_practical | 6 | 9 | 0.45 | 0.45 |

## Gate

- hiya: one-vs-rest κ = 0.33 < 0.4
- konsensya: one-vs-rest κ = 0.29 < 0.4
- worry: one-vs-rest κ = 0.36 < 0.4
- sadness: one-vs-rest κ = 0.26 < 0.4

Accepted with --accept-kappa: log the reason in analysis-plan.md §11.
