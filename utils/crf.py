import numpy as np

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
except ImportError:
    dcrf = None


class DenseCRF:
    def __init__(self, iter_max=10, pos_w=3, pos_xy_std=3, bi_w=4, bi_xy_std=67, bi_rgb_std=5):
        if dcrf is None:
            raise ImportError("DenseCRF post-processing requires pydensecrf (see the README).")

        self.iter_max = iter_max
        self.pos_w = pos_w
        self.pos_xy_std = pos_xy_std
        self.bi_w = bi_w
        self.bi_xy_std = bi_xy_std
        self.bi_rgb_std = bi_rgb_std

    def __call__(self, image: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Refines (C, H, W) class probabilities given the (H, W, 3) uint8 image."""
        C, H, W = probs.shape

        d = dcrf.DenseCRF2D(W, H, C)
        d.setUnaryEnergy(unary_from_softmax(probs))
        d.addPairwiseGaussian(
            sxy=self.pos_xy_std,
            compat=self.pos_w,
            kernel=dcrf.DIAG_KERNEL,
            normalization=dcrf.NORMALIZE_SYMMETRIC,
        )
        d.addPairwiseBilateral(
            sxy=self.bi_xy_std,
            srgb=self.bi_rgb_std,
            rgbim=image,
            compat=self.bi_w,
            kernel=dcrf.DIAG_KERNEL,
            normalization=dcrf.NORMALIZE_SYMMETRIC,
        )

        Q = d.inference(self.iter_max)
        return np.array(Q).reshape((C, H, W))
