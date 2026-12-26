import deepmimo as dm
import numpy as np

# Load scenario
dataset = dm.load('O1_28')

# Plot power coverage map
dm.plot_coverage(dataset.rx_pos, dataset.power[:],
    bs_pos=dataset.tx_pos.T,
    title="Power Coverage Map (dB)")