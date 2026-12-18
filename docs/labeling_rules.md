# Personal phone test set

Paper includes cardboard. Both materials use ID 1 and the stable path key `paper_cardboard`.

Collect 75 photos for each class. Capture one clear target object per frame. Vary the lighting, background, distance, brand, shape and angle across objects. Avoid burst shots and near duplicates. Assign an object ID to each physical object and reuse it on other views of the same item.

| Class key | Include |
|---|---|
| plastic | Clearly identifiable plastic bottles, tubs and packaging |
| paper_cardboard | Bare paper, newspapers and identifiable cardboard boxes |
| glass | Intact bottles and jars made of glass |
| metal | Aluminum beverage cans and steel food cans |

Exclude ambiguous composites, mixed waste, hazardous items and broken glass. Keep private originals with their metadata for the defense. Review public copies for faces, addresses, names and identifying details. Remove metadata and check the resulting aspect and orientation. Replace any inappropriate photo before freezing. No downloaded, synthetic, shared or RealWaste images belong in this set.

Use the columns in `data/test_labels.template.csv`. Copy it to `data/test_labels.csv` before entering labels. Use repository-relative paths such as `data/test/glass/glass_001.jpg`. Reference real labeled examples in the README after collection. If the freeze script flags visual matches, review the images and remove any same-object or near-duplicate match before freezing. For a confirmed false positive, write `left,right,decision,notes` in `data/test_similarity_review.csv` with decision `different_physical_objects` and a reason. After the public freeze commit, preserve photos, labels and manifest exactly.

For HEIC originals, start with the private `data/test_selection.template.csv` schema. Each `source_path` is relative to the private photo directory. Use a human-reviewed material label and reuse an `object_id` for confirmed distinct views of the same item. The export command creates JPEG copies without embedded source metadata and writes a matching `test_labels.csv`. Check the copies for private information visible in the image before adding them to the repository.

The approved collection keeps its four folder-derived labels. In its manifest a blank object ID means physical identity was not confirmed. Visual similarity alone cannot establish which views show the same physical object. A file-level score can therefore overweight repeated views. See the test set notes for scope, privacy edits, and other limitations.
