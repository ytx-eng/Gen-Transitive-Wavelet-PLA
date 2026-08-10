"""Gen-Transitive Wavelet PLA  losses package"""
# [bundle-portable 2026-08-05 19:50] updated import paths to new structure
from .classification import (
    CrossEntropyLoss,
)
from .classification import (
    CosFaceAngularLoss,
    PrototypeSimilarityLoss,
)
from .transitive_loss import TransitiveAuthLoss, SeparationLoss
from .generation_loss import (
    IdentityPreserveGenLoss,
    StyleMMDLoss,
    DiffusionLoss,
    TransitiveAuthGenLoss,
)
from .joint_loss import JointLoss, JointLossWeights
