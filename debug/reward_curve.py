import numpy as np
import matplotlib.pyplot as plt

vl = 2
x = np.linspace(0, 5, 100)
y = -0.1 /vl**2 * (x-vl)**2 + 0.1
plt.plot(x, y)
plt.show()

