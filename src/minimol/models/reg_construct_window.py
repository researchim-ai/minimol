"""Own reporter encoder focused on the full insert and nearby fixed context."""

from minimol.models.construct_reg_v2 import ConstructRegV2


class WindowConstructReg(ConstructRegV2):
    def __init__(self, recipe="construct_2m", flanks=None, window_bp=320):
        if type(window_bp) is not int or window_bp < 200 or window_bp > 600 or window_bp % 2:
            raise ValueError("even reporter window between200 and600bp required")
        super().__init__(recipe, flanks)
        self.window_bp = window_bp

    def crop_construct(self, full):
        if full.ndim != 3 or full.shape[1:] != (6, 600):
            raise ValueError("full six-channel600bp reporter construct required")
        start = (600 - self.window_bp) // 2
        return full[..., start : start + self.window_bp]

    def forward_construct(self, full):
        return super().forward_construct(self.crop_construct(full))
