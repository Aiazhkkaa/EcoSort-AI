# RealWaste provenance and audit

Sam Single, Saeid Iranmanesh, and Raad Raad (2023), [RealWaste](https://doi.org/10.24432/C5SS4G), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/908/realwaste). UCI applies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the creators, link the source and license, and identify changes when sharing this adaptation.

The official [ZIP](https://archive.ics.uci.edu/static/public/908/realwaste.zip) contains 4,752 real RGB JPEGs taken at landfill reception. EcoSort removes four out-of-scope classes and maps the five remaining labels to four project classes. The upstream Paper and Cardboard labels both map to display class Paper (ID 1, stable manifest key paper_cardboard). The files' image pixels and bytes were preserved. See the audit for source counts, archive SHA-256, invalid-image checks and duplicate checks.

The audit decoded all 4,752 files. Exact checks found no duplicates. A 128-bit difference hash at distance 10 flagged Metal_216 and Metal_217. Visual review found the same distinctively marked cylinder in a nearly identical view. The build retains Metal_216 and excludes Metal_217. The final split stratifies approximately 80/20 by original label with seed 42. It preserves source class proportions, including Paper and Cardboard separately when dividing the merged class. It does not make all class totals equal. Site photos have no reliable physical-object IDs. Perceptual hashing can miss different views of the same item, and source labels were not independently verified for every image.

RealWaste supplies development data only. The official source links and audit apply to RealWaste, not to the student's test photos.

## Reserve source: TrashNet

Gary Thung and Mindy Yang, [TrashNet project and original release notes](https://github.com/garythung/trashnet). The [authors' dataset card](https://huggingface.co/datasets/garythung/trashnet) identifies the dataset as MIT, and the [repository license](https://github.com/garythung/trashnet/blob/master/LICENSE) records the copyright and permission notice. Retain that notice and acknowledge the dataset creators if redistributing.

The original [resized archive](https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip) was downloaded and its ZIP integrity was verified. The 2,527 JPEGs all decoded at 512×384. The audit counted 482 Plastic, 594 Paper, 403 Cardboard, 501 Glass, 410 Metal and 137 Trash. The project mapping would merge Paper and Cardboard and omit Trash, yielding 2,390 candidates before cleaning. These are controlled-background photos and differ from RealWaste's landfill reception setting.

The pixel audit found three exact duplicate pairs with different source labels. The pairs are glass115/metal91, glass176/plastic152 and glass389/plastic332. TrashNet remains a reserve source. It does not enter the fixed experiment splits or the personal test set. See [archive checks](../data/trashnet_audit.json).

## Train and validation review

The verified UCI ZIP produced the same split manifest byte for byte on a clean rebuild. Every retained file's hash, source folder, original filename, project class ID and destination were checked. A visual spot check covered 60 frames, six from each source label in each split (seed 42, separate samples for paper and cardboard). Filenames and labels confirm provenance. Landfill photos can still contain multiple materials, and a visual spot check cannot certify every upstream label.

Run `python -m scripts.prepare_realwaste --review-pairs` for an additional cross-split comparison of every training image with every validation image. The test combines a 63-bit perceptual hash and a 128-bit difference hash. The only candidate in this release was Metal_113 in train and Metal_179 in validation (distances 8 and 22). The full images show a blue personal-care aerosol and a black insecticide can with different packaging. Both images were retained. The checks found no confirmed cross-split duplicate. Different views of one object can evade these checks.
