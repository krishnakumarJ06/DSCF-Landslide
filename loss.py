"""
loss.py

Loss Functions for DSCF-LDNet

Implements

1. Dice Loss
2. Binary Cross Entropy Loss
3. Dice + BCE Combined Loss

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Dice Loss

class DiceLoss(nn.Module):
    """
    Dice Loss for binary semantic segmentation.

    Formula

        Dice = (2TP + smooth)
               -----------------------
               (2TP + FP + FN + smooth)

        Loss = 1 - Dice
    """

    def __init__(
        self,
        smooth: float = 1.0,
    ):

        super().__init__()

        self.smooth = smooth

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        if prediction.shape != target.shape:
            raise ValueError(
                "Prediction and target must have the same shape."
            )

        prediction = torch.sigmoid(prediction)

        prediction = prediction.contiguous().view(-1)

        target = target.float().contiguous().view(-1)

        intersection = (prediction * target).sum()

        denominator = (
            prediction.sum()
            + target.sum()
        )

        dice = (
            (2.0 * intersection + self.smooth)
            /
            (denominator + self.smooth)
        )

        return 1.0 - dice

# Binary Cross Entropy Loss

class BinaryCrossEntropyLoss(nn.Module):
    """
    Wrapper around BCEWithLogitsLoss.

    Expects raw logits from the model.
    """

    def __init__(self):

        super().__init__()

        self.loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        target = target.float()

        return self.loss(
            prediction,
            target,
        )

# Dice + BCE Loss

class DiceBCELoss(nn.Module):
    """
    Combined Dice Loss and BCE Loss.

    Total Loss

        loss =
            dice_weight * DiceLoss
          + bce_weight  * BCE
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = 1.0,
    ):

        super().__init__()

        if dice_weight < 0 or bce_weight < 0:
            raise ValueError(
                "Loss weights must be non-negative."
            )

        total = dice_weight + bce_weight

        if total == 0:
            raise ValueError(
                "At least one loss weight must be positive."
            )

        self.dice_weight = dice_weight / total
        self.bce_weight = bce_weight / total

        self.dice = DiceLoss(
            smooth=smooth,
        )

        self.bce = BinaryCrossEntropyLoss()

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        dice_loss = self.dice(
            prediction,
            target,
        )

        bce_loss = self.bce(
            prediction,
            target,
        )

        total_loss = (
            self.dice_weight * dice_loss
            +
            self.bce_weight * bce_loss
        )

        return total_loss

    def get_loss_components(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ):

        dice_loss = self.dice(
            prediction,
            target,
        )

        bce_loss = self.bce(
            prediction,
            target,
        )

        total_loss = (
            self.dice_weight * dice_loss
            +
            self.bce_weight * bce_loss
        )

        return {

            "dice_loss": float(dice_loss.detach()),

            "bce_loss": float(bce_loss.detach()),

            "total_loss": float(total_loss.detach()),

        }
# Focal Loss

class FocalLoss(nn.Module):
    """
    Binary Focal Loss.

    Useful for highly imbalanced datasets.

    Parameters
    ----------
    alpha : float
        Positive class weighting.

    gamma : float
        Focusing parameter.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):

        super().__init__()

        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        target = target.float()

        bce = F.binary_cross_entropy_with_logits(
            prediction,
            target,
            reduction="none",
        )

        probability = torch.sigmoid(prediction)

        pt = torch.where(
            target == 1,
            probability,
            1 - probability,
        )

        focal_weight = (
            self.alpha
            * torch.pow(
                1.0 - pt,
                self.gamma,
            )
        )

        loss = focal_weight * bce

        return loss.mean()

# Tversky Loss

class TverskyLoss(nn.Module):
    """
    Tversky Loss.

    Generalization of Dice Loss.

    alpha controls False Positives

    beta controls False Negatives
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1.0,
    ):

        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        prediction = torch.sigmoid(prediction)

        prediction = prediction.view(-1)

        target = target.float().view(-1)

        tp = (
            prediction * target
        ).sum()

        fp = (
            prediction * (1 - target)
        ).sum()

        fn = (
            (1 - prediction) * target
        ).sum()

        score = (
            tp + self.smooth
        ) / (
            tp
            + self.alpha * fp
            + self.beta * fn
            + self.smooth
        )

        return 1.0 - score

# Deep Supervision Loss

class DeepSupervisionLoss(nn.Module):
    """
    Loss for auxiliary decoder outputs.

    Expected Inputs
    ---------------

    prediction :
        Main prediction

    aux_outputs :
        List/Tuple of auxiliary predictions

    target :
        Ground-truth mask
    """

    def __init__(
        self,
        criterion=None,
        aux_weight: float = 0.4,
    ):

        super().__init__()

        if criterion is None:

            criterion = DiceBCELoss()

        self.criterion = criterion

        self.aux_weight = aux_weight

    def forward(
        self,
        prediction,
        aux_outputs,
        target,
    ):

        total_loss = self.criterion(
            prediction,
            target,
        )

        if aux_outputs is None:

            return total_loss

        if not isinstance(
            aux_outputs,
            (tuple, list),
        ):

            aux_outputs = [aux_outputs]

        for aux in aux_outputs:

            total_loss += (
                self.aux_weight
                * self.criterion(
                    aux,
                    target,
                )
            )

        return total_loss

# Loss Factory

def build_loss(
    name: str = "dice_bce",
):
    """
    Returns a configured loss function.
    """

    name = name.lower()

    losses = {

        "dice": DiceLoss(),

        "bce": BinaryCrossEntropyLoss(),

        "dice_bce": DiceBCELoss(),

        "focal": FocalLoss(),

        "tversky": TverskyLoss(),

    }

    if name not in losses:

        raise ValueError(
            f"Unknown loss '{name}'. "
            f"Available: {list(losses.keys())}"
        )

    return losses[name]
# Unit Tests

def _test_dice_loss():

    print("\nTesting DiceLoss")

    criterion = DiceLoss()

    prediction = torch.randn(
        2,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            2,
            1,
            256,
            256,
        ),
    ).float()

    loss = criterion(
        prediction,
        target,
    )

    assert torch.is_tensor(loss)

    assert loss.ndim == 0

    print(f"✓ Dice Loss : {loss.item():.6f}")

def _test_bce_loss():

    print("\nTesting BinaryCrossEntropyLoss")

    criterion = BinaryCrossEntropyLoss()

    prediction = torch.randn(
        2,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            2,
            1,
            256,
            256,
        ),
    ).float()

    loss = criterion(
        prediction,
        target,
    )

    assert torch.is_tensor(loss)

    print(f"✓ BCE Loss : {loss.item():.6f}")

def _test_dice_bce():

    print("\nTesting DiceBCELoss")

    criterion = DiceBCELoss()

    prediction = torch.randn(
        2,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            2,
            1,
            256,
            256,
        ),
    ).float()

    loss = criterion(
        prediction,
        target,
    )

    components = criterion.get_loss_components(
        prediction,
        target,
    )

    print(
        f"Dice : {components['dice_loss']:.6f}"
    )

    print(
        f"BCE  : {components['bce_loss']:.6f}"
    )

    print(
        f"Total: {components['total_loss']:.6f}"
    )

    assert torch.is_tensor(loss)

    print("✓ DiceBCELoss Passed")

def _test_focal_loss():

    print("\nTesting FocalLoss")

    criterion = FocalLoss()

    prediction = torch.randn(
        2,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            2,
            1,
            256,
            256,
        ),
    ).float()

    loss = criterion(
        prediction,
        target,
    )

    print(f"✓ Focal Loss : {loss.item():.6f}")

def _test_tversky_loss():

    print("\nTesting TverskyLoss")

    criterion = TverskyLoss()

    prediction = torch.randn(
        2,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            2,
            1,
            256,
            256,
        ),
    ).float()

    loss = criterion(
        prediction,
        target,
    )

    print(f"✓ Tversky Loss : {loss.item():.6f}")

def _test_deep_supervision():

    print("\nTesting DeepSupervisionLoss")

    criterion = DeepSupervisionLoss()

    prediction = torch.randn(
        2,
        1,
        256,
        256,
    )

    aux_outputs = [

        torch.randn(
            2,
            1,
            256,
            256,
        ),

        torch.randn(
            2,
            1,
            256,
            256,
        ),

        torch.randn(
            2,
            1,
            256,
            256,
        ),

    ]

    target = torch.randint(
        0,
        2,
        (
            2,
            1,
            256,
            256,
        ),
    ).float()

    loss = criterion(
        prediction,
        aux_outputs,
        target,
    )

    print(
        f"✓ Deep Supervision Loss : {loss.item():.6f}"
    )

# Example Usage

def example_usage():

    criterion = DiceBCELoss()

    prediction = torch.randn(
        1,
        1,
        256,
        256,
    )

    target = torch.randint(
        0,
        2,
        (
            1,
            1,
            256,
            256,
        ),
    ).float()

    loss = criterion(
        prediction,
        target,
    )

    print("\nExample")

    print("-" * 50)

    print(f"Loss : {loss.item():.6f}")

# Test Runner

def run_all_tests():

    print("=" * 70)

    print("Loss Function Test Suite")

    print("=" * 70)

    _test_dice_loss()

    _test_bce_loss()

    _test_dice_bce()

    _test_focal_loss()

    _test_tversky_loss()

    _test_deep_supervision()

    print("\nAll loss tests passed successfully.")

# Main

if __name__ == "__main__":

    run_all_tests()

    example_usage()

    print("\nloss.py executed successfully.")
