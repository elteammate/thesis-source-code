from optimizers.adam import Adam
from optimizers.momentum import Momentum
from optimizers.rmsprop import RMSProp
from optimizers.filtered_adam import FourierAdam, DCTAdam, HadamardAdam

optimizers = [
    Adam(),
    Momentum(),
    RMSProp(),
    FourierAdam(),
    DCTAdam(),
    HadamardAdam(),
]
