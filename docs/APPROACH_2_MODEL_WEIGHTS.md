# Approach 2 model weight inventory

File integrity and deployment selection, not deserialization safety, model accuracy or complete Docker backup

Active weight files: **6**. All paths are absolute.

Files are not inside the APK. A digest confirms bytes, not training quality or licensing.

## Local weight files

### backend/assets/baseline-yolo12s.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\baseline-yolo12s.pt`
- Bytes: 19,006,455
- SHA-256: `e915c2c4286e3f6f8610ef106fa3f94a7b8c19b30eccede5887e22c33ef75f58`
- Selection: **unused_baseline** — Original visual baseline, not selected by server

### backend/assets/breed-full-best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\breed-full-best.pt`
- Bytes: 19,041,562
- SHA-256: `935fd470fb3694408464dd2112e23f47fee33a8a5086823ffe0ae1607c6c9247`
- Selection: **active** — Crop-only visual breed detector; CUDA

### backend/assets/depth_pro.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\depth_pro.pt`
- Bytes: 1,904,446,787
- SHA-256: `3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce`
- Selection: **optional_disabled** — Depth Pro distance estimation; distance is disabled

### backend/assets/dog-openimages-aug-best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\dog-openimages-aug-best.pt`
- Bytes: 18,938,522
- SHA-256: `6822500a4bf2f503f4c16eb44c7475d7795bfbceb973a7af80d8f00f51ed34c8`
- Selection: **active** — Fine-tuned dog boxes; CUDA visual worker

### backend/assets/realesr-general-x4v3.pth

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\realesr-general-x4v3.pth`
- Bytes: 4,885,111
- SHA-256: `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`
- Selection: **optional_high_resolution** — Real-ESRGAN crop enhancement; only high-resolution preset, disabled in matching demo

### backend/assets/audio/Cnn6.pth

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\audio\Cnn6.pth`
- Bytes: 23,698,321
- SHA-256: `8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275`
- Selection: **active** — Frozen PANNs 527-class AudioSet CPU proposals

### backend/assets/audio/dogspeak-full-best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\audio\dogspeak-full-best.pt`
- Bytes: 107,847
- SHA-256: `bf5634a94f9f6ca6707cdae608e2a2f4627f32de464b4dcb0c96669d0d9a3fff`
- Selection: **active** — Five-breed full-data DogSpeak CNN; exploratory 256-D features, not dog ID

### backend/assets/audio/dogflw/dog_face_landmarks_full.tflite

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\audio\dogflw\dog_face_landmarks_full.tflite`
- Bytes: 11,549,008
- SHA-256: `4036cd3d332f75be99e267b414ab74e08d4c3a2d4e123d5df7db543b995dcaca`
- Selection: **active** — DogFLW 46 landmarks; isolated TF CPU

### backend/assets/audio/dogflw/dog_face_localizer.tflite

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\audio\dogflw\dog_face_localizer.tflite`
- Bytes: 17,268,364
- SHA-256: `bf13f179335cec6046f5f158e218d4f5ef577f04af2896dbe8afbddc1e814b9d`
- Selection: **active** — DogFLW face localization; isolated TF CPU

### models/breed_detection/runs/smoke_layout_validation/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_detection\runs\smoke_layout_validation\weights\best.pt`
- Bytes: 19,102,554
- SHA-256: `b4b83d8ab597505591ec195cd953e842aeb79d17b895c65e4dde7913a4ffcc66`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_detection/runs/smoke_layout_validation/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_detection\runs\smoke_layout_validation\weights\last.pt`
- Bytes: 19,102,554
- SHA-256: `24c26fe571f946be5d11b1318cac50901e56687e85e6fcdb18fe68f7b5d9253c`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_detection/runs/smoke_yolo12s_130breeds_992/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_detection\runs\smoke_yolo12s_130breeds_992\weights\best.pt`
- Bytes: 19,102,426
- SHA-256: `0a34741b3f2625f9d3e5fa2bf856a0f7406aff11b50336393f565057a9cd0acd`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_detection/runs/smoke_yolo12s_130breeds_992/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_detection\runs\smoke_yolo12s_130breeds_992\weights\last.pt`
- Bytes: 19,102,426
- SHA-256: `470c85525dc2206fb9cc3cb741518d611a65aaf26bfe2ae653f67c6796ba82d4`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_detection/runs/smoke_yolo12s_992/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_detection\runs\smoke_yolo12s_992\weights\best.pt`
- Bytes: 18,999,258
- SHA-256: `da711f43961b86d27715cf9e34337af3977c4cd9f4618cb28373546d4fb3384f`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_detection/runs/smoke_yolo12s_992/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_detection\runs\smoke_yolo12s_992\weights\last.pt`
- Bytes: 18,999,258
- SHA-256: `1d09df7b5bd955be8c07460e7acd550a076499a2ec9ae7fe4d79dd0b10ce303c`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\best.pt`
- Bytes: 19,041,562
- SHA-256: `935fd470fb3694408464dd2112e23f47fee33a8a5086823ffe0ae1607c6c9247`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch0.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch0.pt`
- Bytes: 56,336,970
- SHA-256: `67d9456f3607630a3a249a730441e596e65259f63620fff93e1781b932d6846b`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch10.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch10.pt`
- Bytes: 56,338,762
- SHA-256: `8f264b40ccccebe485368eb59e142d3bd6bfb0bedec2249cdd07aca9db357274`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch20.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch20.pt`
- Bytes: 56,340,490
- SHA-256: `bc1bb183162297a45be114c502c7b7482983815d9de0cda864ce01e209304b16`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch30.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch30.pt`
- Bytes: 56,342,218
- SHA-256: `cd4c25103be19b00bb8cdf37741c2b5e7c44fb791ec8542b978c0ba89df2d390`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch40.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch40.pt`
- Bytes: 56,343,946
- SHA-256: `83ef9631a76d880d0b5a14cb9f5e40eaefa1686a839d3559bbb01106ec2aee4c`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch50.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch50.pt`
- Bytes: 56,345,674
- SHA-256: `52b0ae8a960df7936dccdecb0bf23381d726c93e2d310707c0b8f1bc09968ecc`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch60.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch60.pt`
- Bytes: 56,347,402
- SHA-256: `1cd0c2ef75cc6b27d93676a1ca40914bb18cb1974cf8ca5ce66fe7f168677e7d`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch70.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch70.pt`
- Bytes: 56,349,130
- SHA-256: `b6203c25d9c673eac2d60c3e5ce82cd20616f4e9bd69d5d66ecdf86f0c224e70`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch80.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch80.pt`
- Bytes: 56,350,858
- SHA-256: `0107788def8fcf5432e8c7dffe2413b4855b29b713b0c71ca0cc7916660886e9`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/epoch90.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\epoch90.pt`
- Bytes: 56,352,586
- SHA-256: `0ba50663de1672ee48771844ff4b693b7d2e6c2a791f19aef12f995a8e579b0b`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/breed_recognition/yolo12s_960_full_701515_20261007_014943/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\breed_recognition\yolo12s_960_full_701515_20261007_014943\weights\last.pt`
- Bytes: 19,041,562
- SHA-256: `a466b330aed4f75842bc1e7a71651d6df3ce260186ee56e2330b570912f839ca`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s.pt`
- Bytes: 19,006,455
- SHA-256: `e915c2c4286e3f6f8610ef106fa3f94a7b8c19b30eccede5887e22c33ef75f58`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/smoke_yolo12s_960_openimages_aug_20261011_150702/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\smoke_yolo12s_960_openimages_aug_20261011_150702\weights\best.pt`
- Bytes: 18,991,642
- SHA-256: `564eec18f9c966deb0347ee9d61840ef956211f09bb8d7a7dc02ac6954685c26`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/smoke_yolo12s_960_openimages_aug_20261011_150702/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\smoke_yolo12s_960_openimages_aug_20261011_150702\weights\last.pt`
- Bytes: 18,991,642
- SHA-256: `65c1732276102f665d8bcbf961359c7f1bbe30070b4b030b9c41ef8e215e25d4`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\best.pt`
- Bytes: 18,938,522
- SHA-256: `6822500a4bf2f503f4c16eb44c7475d7795bfbceb973a7af80d8f00f51ed34c8`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch0.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch0.pt`
- Bytes: 56,035,018
- SHA-256: `c8ed168f5c32c2cfb8ec9926fecbb2dd58252848961f412d96c9100d29188572`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch10.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch10.pt`
- Bytes: 56,036,746
- SHA-256: `20a44dd8897a16b928b415deced188af3720fd0427ec042c38217d45ea2cfc3e`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch20.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch20.pt`
- Bytes: 56,038,474
- SHA-256: `c42e24c98f914c5e07d6c3b852f4f1963e3e0c6b0aa756cd56dacdbbbf7c606d`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch30.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch30.pt`
- Bytes: 56,040,202
- SHA-256: `ec536dfdfaf3aeae53c8e80b50a09144604f510dc2f9bae1294bff1881cd2fd8`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch40.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch40.pt`
- Bytes: 56,041,930
- SHA-256: `8199c62f586c1641c2c22684ddb12bd6febb5a7b1eaa5372706ed64d303d9b59`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch50.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch50.pt`
- Bytes: 56,043,658
- SHA-256: `bfc6e760e09ae8037d50592c9a97231fa1bb86dfaaa12a72917432b4d40762cd`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch60.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch60.pt`
- Bytes: 56,045,386
- SHA-256: `29221d5f9edf66f661c949fc8418d1e10bc729efd37b0c55ebb7810cde477abf`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch70.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch70.pt`
- Bytes: 56,047,114
- SHA-256: `9ab354ce02d3a391d7c15263ba9309fab0958d1df1c4e4cce9bed553ceb6b96a`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch80.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch80.pt`
- Bytes: 56,048,842
- SHA-256: `f68452af1eefe55b6703a6ce6cb4d4e9a6435cfae3d6c72d610e5f5f88553a5d`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/epoch90.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\epoch90.pt`
- Bytes: 56,050,634
- SHA-256: `08485d33bca09ee91e17e097bb9b4e0866e38452db1312ea1bac193ffc6d22db`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/dog_recognition/yolo12s_960_openimages_aug_20261011_150702/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\dog_recognition\yolo12s_960_openimages_aug_20261011_150702\weights\last.pt`
- Bytes: 18,938,522
- SHA-256: `5b9cd817c925e557991dcdda0afcf5086386d7e950c3b4c2a938c6d19ad7fac0`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/pretrained/yolo12s.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\pretrained\yolo12s.pt`
- Bytes: 19,006,455
- SHA-256: `e915c2c4286e3f6f8610ef106fa3f94a7b8c19b30eccede5887e22c33ef75f58`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### models/pretrained/yolo26n.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\models\pretrained\yolo26n.pt`
- Bytes: 5,544,453
- SHA-256: `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/smoke_yolo12s_960_full_701515_20261007_014943/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\smoke_yolo12s_960_full_701515_20261007_014943\weights\best.pt`
- Bytes: 19,094,682
- SHA-256: `b38d3be28e16ba76799a9ed8f9b1e640f0b15173dfc416ae24e8f0456ecc04e5`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/smoke_yolo12s_960_full_701515_20261007_014943/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\smoke_yolo12s_960_full_701515_20261007_014943\weights\last.pt`
- Bytes: 19,094,682
- SHA-256: `03aafe117b6e88794e5025cb53f11604797c99a866c704fcc4fd14b3f121c330`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_existing_20261007_013950/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_existing_20261007_013950\weights\best.pt`
- Bytes: 75,235,907
- SHA-256: `4005cbdc83c8e791148feba159f3828c7bcbabdf421f8e95713e4420a2b390e6`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_existing_20261007_013950/weights/epoch0.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_existing_20261007_013950\weights\epoch0.pt`
- Bytes: 75,235,267
- SHA-256: `306deb58aa77651b61648819422bb52c65531a23166eefce5de0aa73bcdbf074`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_existing_20261007_013950/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_existing_20261007_013950\weights\last.pt`
- Bytes: 75,236,291
- SHA-256: `8937ddd5e1bbd360898ea80070e81433968f7b2c1f38d5b836e24550cdb23c20`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/best.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\best.pt`
- Bytes: 19,041,562
- SHA-256: `935fd470fb3694408464dd2112e23f47fee33a8a5086823ffe0ae1607c6c9247`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch0.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch0.pt`
- Bytes: 56,336,970
- SHA-256: `67d9456f3607630a3a249a730441e596e65259f63620fff93e1781b932d6846b`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch10.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch10.pt`
- Bytes: 56,338,762
- SHA-256: `8f264b40ccccebe485368eb59e142d3bd6bfb0bedec2249cdd07aca9db357274`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch20.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch20.pt`
- Bytes: 56,340,490
- SHA-256: `bc1bb183162297a45be114c502c7b7482983815d9de0cda864ce01e209304b16`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch30.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch30.pt`
- Bytes: 56,342,218
- SHA-256: `cd4c25103be19b00bb8cdf37741c2b5e7c44fb791ec8542b978c0ba89df2d390`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch40.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch40.pt`
- Bytes: 56,343,946
- SHA-256: `83ef9631a76d880d0b5a14cb9f5e40eaefa1686a839d3559bbb01106ec2aee4c`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch50.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch50.pt`
- Bytes: 56,345,674
- SHA-256: `52b0ae8a960df7936dccdecb0bf23381d726c93e2d310707c0b8f1bc09968ecc`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch60.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch60.pt`
- Bytes: 56,347,402
- SHA-256: `1cd0c2ef75cc6b27d93676a1ca40914bb18cb1974cf8ca5ce66fe7f168677e7d`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch70.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch70.pt`
- Bytes: 56,349,130
- SHA-256: `b6203c25d9c673eac2d60c3e5ce82cd20616f4e9bd69d5d66ecdf86f0c224e70`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch80.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch80.pt`
- Bytes: 56,350,858
- SHA-256: `0107788def8fcf5432e8c7dffe2413b4855b29b713b0c71ca0cc7916660886e9`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/epoch90.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\epoch90.pt`
- Bytes: 56,352,586
- SHA-256: `0ba50663de1672ee48771844ff4b693b7d2e6c2a791f19aef12f995a8e579b0b`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

### weights/yolo12s_960_full_701515_20261007_014943/weights/last.pt

- Path: `C:\Work\Classes\Animal_Vocalization_Approach2\weights\yolo12s_960_full_701515_20261007_014943\weights\last.pt`
- Bytes: 19,041,562
- SHA-256: `a466b330aed4f75842bc1e7a71651d6df3ce260186ee56e2330b570912f839ca`
- Selection: **not_selected** — Preserved base/research weight; not selected by deployed config

## Other configured research checkpoints

These original declarations may use Linux paths/placeholders. Not active Windows deployment instructions.

- `C:\Work\Classes\Animal_Vocalization_Approach2\backend\audio-visual.matching.example.json` / `checkpoint`: `C:/REPLACE_WITH_AUDIO_MODEL_FOLDER/Cnn6.pth`; declared SHA-256: `8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\backend\audio-visual.matching.example.json` / `bark_matching.checkpoint`: `C:/REPLACE_WITH_AUDIO_MODEL_FOLDER/dogspeak-full-best.pt`; declared SHA-256: `bf5634a94f9f6ca6707cdae608e2a2f4627f32de464b4dcb0c96669d0d9a3fff`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\backend\audio-visual.panns.example.json` / `checkpoint`: `C:/REPLACE_WITH_AUDIO_MODEL_FOLDER/Cnn6.pth`; declared SHA-256: `8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.sandbox.example.json` / `weights`: `/workspace/Animal_Vocalization/backend/assets/dog-openimages-aug-best.pt`; declared SHA-256: `not provided`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.sandbox.example.json` / `breed_weights`: `/workspace/Animal_Vocalization/backend/assets/breed-full-best.pt`; declared SHA-256: `not provided`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\configs\audio_visual.m1.panns.json` / `checkpoint`: `/workspace/av_m1_artifacts/panns/Cnn6.pth`; declared SHA-256: `8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\configs\audio_visual.m1.sed.chunked.json` / `checkpoint`: `/workspace/av_m1_artifacts/panns/Cnn14_DecisionLevelMax.pth`; declared SHA-256: `dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\configs\audio_visual.m1.sed.json` / `checkpoint`: `/workspace/av_m1_artifacts/panns/Cnn14_DecisionLevelMax.pth`; declared SHA-256: `dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\configs\audio_visual.m1.yamnet.json` / `checkpoint`: `/workspace/av_m1_artifacts/yamnet/yamnet.h5`; declared SHA-256: `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`.
- `C:\Work\Classes\Animal_Vocalization_Approach2\configs\audio_visual.m2.visual_encoder.json` / `checkpoint`: `/workspace/av_m2_artifacts/mobilenet_v3_small.pth`; declared SHA-256: `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`.

## Docker-only/original artifact inventory

Sizes come from the preserved external inventory; this task did not rehash every external file. Duplicates in a delivery bundle do not imply distinct models. Null hashes are intentional.

- `/workspace/av_m2_artifacts/mobilenet_v3_small.pth` — 10,306,551 bytes; external hash not independently verified here.
- `/workspace/uta_breed_full_artifacts/best.pt` — 107,847 bytes; external hash not independently verified here.
- `/workspace/av_m1_artifacts/panns/Cnn14_DecisionLevelMax.pth` — 327,428,481 bytes; external hash not independently verified here.
- `/workspace/av_m1_artifacts/panns/Cnn6.pth` — 23,698,321 bytes; external hash not independently verified here.
- `/workspace/av_m1_artifacts/yamnet/yamnet.h5` — 15,296,092 bytes; external hash not independently verified here.
- `/workspace/av_m1_artifacts/event-head-v1/weights.npz` — 161,690 bytes; external hash not independently verified here.
- `/workspace/av_m3_artifacts/dogflw/dog_face_localizer.tflite` — 17,268,364 bytes; external hash not independently verified here.
- `/workspace/av_m3_artifacts/dogflw/dog_face_landmarks_full.tflite` — 11,549,008 bytes; external hash not independently verified here.
- `/workspace/av_m3_artifacts/avatar-active-barker-head-100epochs/head.npz` — 19,487 bytes; external hash not independently verified here.
- `/workspace/bark_matching_demo/review-bundle/models/Cnn6.pth` — 23,698,321 bytes; external hash not independently verified here.
- `/workspace/bark_matching_demo/review-bundle/models/dogspeak-full-best.pt` — 107,847 bytes; external hash not independently verified here.
- `/workspace/bark_matching_demo/review-bundle/models/dogflw/dog_face_localizer.tflite` — 17,268,364 bytes; external hash not independently verified here.
- `/workspace/bark_matching_demo/review-bundle/models/dogflw/dog_face_landmarks_full.tflite` — 11,549,008 bytes; external hash not independently verified here.
- `/workspace/uta_breed_artifacts/best.pt` — 107,847 bytes; external hash not independently verified here.
