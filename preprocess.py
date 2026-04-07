import numpy as np
import wfdb
import matplotlib.pyplot as plt

record = wfdb.rdrecord('100', pn_dir='mitdb')
signal = record.p_signal[:,0]

plt.plot(signal[:1000])
plt.title("ECG Signal")
plt.show()