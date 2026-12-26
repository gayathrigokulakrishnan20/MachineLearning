import numpy as np
import matplotlib.pyplot as plt
from math import erf

x = np.linspace(-6, 6, 401)
functions = {
    'Sigmoid': lambda x: 1/(1+np.exp(-x)),
    'Tanh': np.tanh,
    'ReLU': lambda x: np.maximum(0,x),
    'Leaky ReLU': lambda x: np.maximum(0.01*x,x),
    'GELU': lambda x: x*0.5*(1+np.vectorize(erf)(x/np.sqrt(2)))
}
for name, f in functions.items():
    plt.plot(x, f(x), label=name)
plt.xlabel('Input'); plt.ylabel('Activation'); plt.legend(); plt.grid(); plt.show()
logits = np.array([2.,1.,0.])
e = np.exp(logits-logits.max())
print('Softmax:', e/e.sum())
for name,f in functions.items():
    print(name, f(np.array([-2.,0.,2.])))
