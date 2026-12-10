import dataset as dataset_module
from dataset import LandslideDataset


def main():
    calls = {"count": 0}
    original = dataset_module._augment_spatial

    def tracked(image, mask):
        calls["count"] += 1
        return original(image, mask)

    dataset_module._augment_spatial = tracked

    train_ds = LandslideDataset(
        mode="train",
        balance_train=True,
        augment_landslide=True,
    )

    positive = [i for i, s in enumerate(train_ds.samples)
                if int(s.get("label", 0)) == 1]
    negative = [i for i, s in enumerate(train_ds.samples)
                if int(s.get("label", 0)) == 0]

    print("\nExperiment 4 sanity check")
    print("Training total:", len(train_ds))
    print("Landslide:", len(positive))
    print("Non-landslide:", len(negative))

    if not positive or not negative:
        raise RuntimeError("Both classes must exist in the training split.")
    if len(positive) != len(negative):
        raise RuntimeError("Training dataset is not balanced.")

    first_pos = train_ds[positive[0]]
    first_neg = train_ds[negative[0]]

    print("Landslide image shape:", tuple(first_pos["image"].shape))
    print("Landslide mask shape:", tuple(first_pos["mask"].shape))
    print("Augmentation calls after fetching landslide and non-landslide:",
          calls["count"])
    if calls["count"] != 1:
        raise RuntimeError("Expected augmentation to execute only for landslide sample.")

    val_ds = LandslideDataset(
        mode="validation",
        balance_train=False,
        augment_landslide=False,
    )
    before = calls["count"]
    _ = val_ds[0]
    if calls["count"] != before:
        raise RuntimeError("Validation sample unexpectedly triggered augmentation.")

    test_ds = LandslideDataset(
        mode="test",
        balance_train=False,
        augment_landslide=False,
    )
    before = calls["count"]
    _ = test_ds[0]
    if calls["count"] != before:
        raise RuntimeError("Test sample unexpectedly triggered augmentation.")

    print("PASS: training is balanced; augmentation triggers on landslide training only.")
    print("PASS: validation/test datasets remain unaugmented.")
    print("No model training was performed.")


if __name__ == "__main__":
    main()
