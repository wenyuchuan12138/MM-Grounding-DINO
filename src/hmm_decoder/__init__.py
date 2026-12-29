"""Latent-State HMM Decoders (Depth Neural-HMM + s1-POMDP + Video CTMC-HMM) for MM-Grounding-DINO."""

from src.hmm_decoder.coxian_hmm import (
    CalibratedThreeStateBase,
    Concat6LMLP18Decoder,
    CoxianInhomogeneousHMMDecoder,
    HomogeneousMarkov18Decoder,
    MemorylessMLP18Decoder,
    PhysicalTrajectoryHMMLoss,
    aggregate_coxian_9to3_transition,
    extract_coupled_kinematics_18d,
)
from src.hmm_decoder.ctmc_video_hmm import CTMCHMMConfig, CTMCHMMEntity, CTMCHMMVideoTracker
from src.hmm_decoder.hmm_pomdp_detector import NeuralHMMPOMDPDetector, select_hmm_s1_macro_rois
from src.hmm_decoder.latent_hmm import LatentHMMConfig, LatentHMMDecoder, LatentHMMOutput
from src.hmm_decoder.mlp_ablation import MemorylessLayerMLPDecoder, PlainConcatMLPDecoder
from src.hmm_decoder.neural_hmm import (
    NeuralHMMLoss,
    NeuralHMMOutput,
    NeuralLatentHMMDecoder,
    extract_trajectory_kinematics,
    stabilize_early_converged_boxes,
)

__all__ = [
    "CTMCHMMConfig",
    "CTMCHMMEntity",
    "CTMCHMMVideoTracker",
    "CalibratedThreeStateBase",
    "Concat6LMLP18Decoder",
    "CoxianInhomogeneousHMMDecoder",
    "HomogeneousMarkov18Decoder",
    "LatentHMMConfig",
    "LatentHMMDecoder",
    "LatentHMMOutput",
    "MemorylessLayerMLPDecoder",
    "MemorylessMLP18Decoder",
    "NeuralHMMLoss",
    "NeuralHMMOutput",
    "NeuralHMMPOMDPDetector",
    "NeuralLatentHMMDecoder",
    "PhysicalTrajectoryHMMLoss",
    "PlainConcatMLPDecoder",
    "aggregate_coxian_9to3_transition",
    "extract_coupled_kinematics_18d",
    "extract_trajectory_kinematics",
    "select_hmm_s1_macro_rois",
    "stabilize_early_converged_boxes",
]
