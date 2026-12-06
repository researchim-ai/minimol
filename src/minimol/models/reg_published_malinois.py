"""Published Malinois weights with the verified variable-length author construct."""
from torch import nn

from minimol.models.reg_author_fresh import AuthorFreshReg
from minimol.models.specialist_adapters import encode_flank, malinois_model


class PublishedMalinois(AuthorFreshReg):
    def __init__(self):
        nn.Module.__init__(self)
        self.network, constants, _ = malinois_model()
        self.register_buffer('left', encode_flank(constants.MPRA_UPSTREAM))
        self.register_buffer('right', encode_flank(constants.MPRA_DOWNSTREAM))
        self.recipe = 'published_malinois'
