# Visual 130-class to DogSpeak five-family compatibility map

## Scope and evidence

`configs/visual_to_dogspeak_families.v1.json` exhaustively assigns each class in
`backend/assets/breed-full-best.pt` to one of the five labels emitted by the
experimental DogSpeak audio head: Chihuahua, German shepherd, Husky, Pitbull and
Shiba Inu. The visual checkpoint SHA-256 is recorded in the mapping. Its embedded
class-name dictionary was inspected statically; the checkpoint was not
deserialized or executed to create this list.

This is a manual compatibility partition requested for the experiment. It is not
measured acoustic similarity, a calibrated breed posterior, a genetic taxonomy,
or evidence that a visible dog made a bark. It must never rename a track, assign
a dog ID, or override unknown/off-screen attribution.

Coverage is 130/130 visual classes:

| DogSpeak compatibility family | Visual classes |
| --- | ---: |
| Chihuahua | 25 |
| German shepherd | 55 |
| Husky | 12 |
| Pitbull | 27 |
| Shiba Inu | 11 |

The evidence tiers are 4 `exact_reference`, 85 `family_heuristic`, and 41
`fallback_heuristic`. Forced fallbacks cover breeds for which the five labels are
not sensible family centers, especially sporting breeds and hounds. The resolver
returns `fallback_withheld` by default. A caller must opt in with
`allow_fallback=True` to expose one of those forced suggestions.

Unknown, mixed and non-checkpoint labels return `unmapped`. If a supplied class
ID conflicts with the normalized label, the result is
`class_id_label_mismatch`. Spaces, hyphens, case and underscores normalize to the
checkpoint spelling, so report labels such as `Border collie`, `Eskimo dog`,
`Black sable` and `wire-haired fox terrier` resolve to their reviewed entries.

## Stable visual-family result

`VisualBreedFamilyMapping.resolve()` always returns the same fields:

```json
{
  "status": "available_prior",
  "audio_family": "husky",
  "suggested_audio_family": "husky",
  "visual_class_id": 2,
  "visual_label": "Siberian_husky",
  "mapping_strength": "exact_reference",
  "rationale": "exact_reference",
  "mapping_version": "visual-130-to-dogspeak-5-v1",
  "score_kind": "coarse_compatibility_family_not_breed_or_identity",
  "calibration_status": "unvalidated_curated_heuristic",
  "source_confirmation_allowed": false,
  "assigned_dog_id": null
}
```

For a withheld fallback, `audio_family` is null and
`suggested_audio_family` retains the forced review-only suggestion. This lets a
report explain why it abstained without silently turning a fallback into active
evidence.

## Stable experimental audio result

`public_audio_breed_result()` validates exactly five finite normalized scores and
returns a bounded result suitable for an opt-in report:

```json
{
  "status": "available_experimental",
  "experimental": true,
  "top_label": "husky",
  "ranking": [
    {"label": "husky", "score": 0.4},
    {"label": "german shepherd", "score": 0.2},
    {"label": "pitbull", "score": 0.2},
    {"label": "chihuahua", "score": 0.1},
    {"label": "shiba inu", "score": 0.1}
  ],
  "model_vocabulary": "dogspeak_5_breed",
  "score_kind": "uncalibrated_softmax_not_identity",
  "calibration_status": "uncalibrated",
  "identity_status": "not_identity",
  "source_confirmation_allowed": false,
  "assigned_dog_id": null
}
```

Equal scores use the frozen vocabulary order for deterministic rendering.

## Safe integration points

The mapping is deliberately disconnected from the default server path. For an
explicitly enabled desktop report:

1. `backend/audio_visual/bark_attribution.py` already receives the five
   `breed_weights` for each bark event from `BreedAudio.encode`. Sanitize those
   private weights with `public_audio_breed_result()` and add the bounded object
   to that event before the raw features are discarded.
2. `validate_matches()` must independently validate or recreate the bounded
   object before `backend/audio_visual/application.py` publishes it. Do not copy
   arbitrary model dictionaries into the public payload.
3. For each final `dog_statistics` row, resolve its visual `breed` using the
   reviewed mapping and publish the result under a compatibility-specific field
   such as `visual_audio_family_compatibility`. Never use the family as a track
   label or identity key.
4. Keep fallback activation behind a separate opt-in setting. Exact/family hints
   still remain unvalidated support cues and cannot independently assign a bark.

The existing curated similarity matrix and this exhaustive partition serve
different experiments. They should not be silently combined or interpreted as
independent probabilistic evidence.
