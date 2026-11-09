# Active-barker app readiness: available models and source labels

Checked 2026-11-08 using primary repositories, papers and publisher metadata.
No model weights, new packages or complete datasets were downloaded; no contact,
license acceptance, training or serving change occurred. A bounded AVATAR example
subset was acquired. This report is the only repository file edited by this task.

There is still **no verified ready dog-specific active-barker checkpoint** with
clear terms and validated same-species attribution. However, AVATAR supplies a
concrete, published human-verified source-box benchmark: the local subset below
can now test whether an automatic producer selects the correct visible dog,
including two-dog and simultaneous-bark cases. This is materially different from
Zenodo's audio-only event labels.

## UTA release recheck

The current public [UTA release](https://github.com/UTA-ACL2/dog_av_id_tracking)
GitHub API tree still resolves to `06ac6b00e7c8c744daee8a4d588f8b96337a7c29`.
No LICENSE, classifier weights, source-video collection or real CVAT annotation
files appeared in that tree. The checkpoint README only lists external model
configuration requirements. The active-barker script requires an external
`vision_only_processed_plus_random1000_weight025_final.joblib`; its implementation
uses ImageBind features despite the top-level README calling this stage VideoMAE.
Thus this remains a methodological reference, not an installable source producer.
No unlicensed code was copied or executed.

Inspected byte hashes: checkpoint README
`cc76884abf0fbe4fd870365520dc2741719946e559296962c6ae06766098d00f`;
active-barker script
`9b25d5ee3349895b53f96a738bb28d30fbf98888a531830c9076d35924afe365`.

## AVATAR: genuine source-box evaluation lead

The [primary paper, section 3.1.3](https://arxiv.org/html/2507.04667v1) describes
model proposals followed by **human verification of the sounding instance** over
short corresponding video segments. SAM generates masks, which humans also
verify. This is published model-assisted/human-verified annotation provenance,
not a license to promote this project's predictions to trusted labels. The
[project](https://hahyeon610.github.io/Video-centric_Audio_Visual_Localization/)
explicitly distinguishes single-source, simultaneous-source, same-category
multi-entity and off-screen cases.

Publisher [HF dataset](https://huggingface.co/datasets/mipal/AVATAR) revision:
`a7f0146ff704799d044133e61137836cacc1c233`. Card declares CC BY4.0;
local card SHA-256:
`e4c703b50f9c7f25609dfd724c882ce845fcd0e834de61af72d80e327ee45016`.
Source videos derive from YouTube/VGGSound. Record per-video provenance and
applicable original-media rights before redistribution; the dataset card alone
is not independent confirmation of each source video's license.

Local subset: `/workspace/av_m3_artifacts/avatar-dog-source-pilot/`.
`acquisition.json` binds every archive member, CRC32, original member size, local
SHA-256, probe and annotation path. Original full archives were NOT downloaded:
metadata ZIP is1,624,245,410bytes; video ZIP is3,785,157,586bytes.
Exact HTTP206 byte ranges retrieved the metadata central directory5,171,870bytes,
its65,557byte tail,26,617bytes of JSON members, and4,759,718bytes for five videos.
Every selected member passed deflate, size and CRC checks. Whole-archive LFS
SHA-256/MD5 verification is not claimed from partial archives.

| Local video stem | Source label rows | Sounding Bark boxes | Relevant conditions |
|---|---:|---:|---|
| i86L3VY3NSg_00000 |5|6|Multi-Entity at44,164,192,258; Mixed-Sound at112 with2active boxes|
| s-YrbLJ-Eh0_00000 |5|10|Every annotated frame has2active Bark boxes|
| bFwgDZm8CJg_00000 |4|4|Single-Sound|
| tOXfOfn_QaA_00020 |5|5|Single-Sound|
| CdaMKHJGr2E_00035 |5|5|Single-Sound; original VGGSound category was dog baying|

Total:24annotated frame observations,30published Bark source boxes. The first
multi-entity example's published frame44 was visually inspected: two dogs are
visible, with the published active box on the left brown dog. This observation
confirms a real same-species selection problem; it does not independently confirm
which dog emitted sound. The rear-facing heads also expose a mouth-visibility
challenge that a semantic dog heatmap cannot solve by itself.

## Clock, identity and label limits

Actual JSON uses `task`, not the card's illustrative `scenario` key, and category
`Bark`. Boxes are `[left, top, width, height]` in original640x360 pixel coordinates.
There are no persistent dog IDs or dense bark onset/offset labels. Annotation
`video_id` omits zero padding from the clip suffix, whereas archive directory
names retain it. Preserve the explicit archive-member-to-file mapping, not a
blind string join. `segmentation` contains polygon coordinate lists; do not treat
it as a ready binary mask or assume the illustrative RLE wording is definitive.

Use the decoded video's original frame ordinals and native PTS. Published decimal
FPS values are metadata, not canonical clocks. Local clips have300or301frames,
with native rates30,30000/1001 or2997/100; audio is a separate44.1kHz stream.
For i86 frame44, its published JPEG was compared to decoded frames42–46: frame44
has the unique lowest mean absolute BGR difference1.2599 versus3.7837/4.0420 for
neighbors. `frame-index-check.json` records this zero-based correspondence check.
It is not proof of physical AV synchronization for every frame/source.

Only the sampled instants carry source-box labels. Do not interpolate them into
whole barking intervals, declare all unmatched detections silent, or fill missing
frames with source labels. Check completeness of each multi-entity annotation
before using a visible unselected dog as a supervised negative. Multiple active
boxes remain a source set, never an arbitrary winner.

All five initially acquired examples are from the VGGSound training-source pool.
Exact overlap with any VGGSound-pretrained model is possible/unknown, so these are
**development diagnostics, not clean held-out generalization evidence**. Split by
original YouTube/source identity, including different temporal excerpts from the
same video, before selecting any later supervised head's train/validation/test.

A broader metadata-only search also identified68AVATARclips sharing a YouTube
source ID with a VGGSound dog category; only5had the identical original VGGSound
start time. Their AVATAR starts differ, so category inheritance is only a search
lead. `additional-dog-source-candidates.json` lists them; actual Bark annotations
and scenario completeness still need checking. No additional videos were fetched.

## Alternative pretrained producers

- [SSL-SaN](https://github.com/xavijuanola/SSL_SaN), commit
  `ee5516d646b404f658696dc386980edd6d3bbda3`, has MIT source and PyTorch inference.
  Its [evaluation README](https://github.com/xavijuanola/SSL_SaN/blob/ee5516d646b404f658696dc386980edd6d3bbda3/evaluate/README.md)
  links an author Google Drive folder containing pretrained localization models.
  The Drive listing was inaccessible here; individual weight size/hash and
  checkpoint-specific terms were not verified. No weights were fetched. It is
  a plausible experimental sound heatmap producer, not a ready dog-vs-dog decision.
- [SCAV official code](https://github.com/happy-new-bears/SCAV), commit
  `fc44f3fddba6fcf91153f532bf17589c67b03f0b`, provides dual-source localization.
  [Official weights](https://huggingface.co/lemonweed6312/SCAV) exist at HF revision
  `5d5ce86c4c05314feb0b73f592111b00d6c90822`, but neither its current code tree
  nor model card supplied a license. Public availability is not permission to
  copy/run the code or redistribute weights; no weight download occurred.
- [AVATAR/TAVLO project](https://hahyeon610.github.io/Video-centric_Audio_Visual_Localization/)
  provides evaluation code and dataset links, but no ready TAVLO inference
  checkpoint was verified in the inspected release. The paper is not a checkpoint.

A real app producer must compute audio-conditioned per-track evidence from the
video, bind it to original intervals and scoped tracks, and preserve abstentions.
Global bark timestamps, randomly selected tracks, sole-visible-dog assignment,
or a heatmap that merely marks all dogs do not satisfy that requirement. The
new published source-box subset can expose those failures before app activation.
No new training is justified from the first24sparse frames alone; further reviewed
source-disjoint examples and a frozen evaluation are needed for an actual learned
association claim.
