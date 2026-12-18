# Personal test set

The photographer confirmed the collection of 300 phone images with 75 assigned to each of Glass, Plastic, Paper and Metal. Classes come from the existing labeled folders. Paper includes cardboard. Every image remains in its original class. Train and validation come from RealWaste and are separate.

Original HEIC files and their camera metadata remain private. The public copies are oriented RGB JPEGs with a 1,600-pixel maximum long edge and stripped source metadata. Private text and identifying details are covered where detected. This changes pixels in selected regions before the freeze while retaining the same photos, class labels and class counts. The exact public bytes are identified by SHA-256 in the test manifest.

Materials can be ambiguous. Some frames show composite items such as glass jars with metal lids or blister packs. The Metal class includes some objects outside canned packaging. Some images show multiple items in a shop display, household items against similar backgrounds, or different views of a potentially repeated physical item. Unverified object identities are blank in the manifest. The test metrics are per image, so repeated views can give an object extra influence. These are limitations of the fixed target set. Metrics apply to this collection and do not establish performance on all phone photos.

No exact file or decoded-pixel overlap was found between the test set and the RealWaste development files. Perceptual fingerprints are a screening tool and can miss different angles of the same physical object. The test set stays fixed for all eight experiments and is reserved for a single final evaluation after validation-based checkpoint selection.

Privacy processing applied opaque masks to 13 images before the freeze. Some masks cover substantial areas of paper pages. This can change the appearance of those test examples and is a further limitation. The release contains neither the original pixels under the masks nor OCR transcripts.

Public freeze commit: `efaff458b32209ced1c95cd7d8e0fdec064e5852`. The public GitHub default branch and the 300 files were verified before starting training.
