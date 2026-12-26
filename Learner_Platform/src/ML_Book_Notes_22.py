import numpy as np
import matplotlib.pyplot as plt
T=60
schedules={'Constant':lambda t:.1,'Step decay':lambda t:.1*.5**(t//15),'Exponential':lambda t:.1*.96**t,'Cosine':lambda t:.005+.095*(1+np.cos(np.pi*t/(T-1)))/2,'Warm-up + cosine':lambda t:.1*(t+1)/5 if t<5 else .005+.095*(1+np.cos(np.pi*(t-5)/(T-6)))/2}
if __name__=='__main__':
 for name,s in schedules.items():
  w=0.; losses=[]
  for t in range(T):
   w-=s(t)*2*(w-3); losses.append((w-3)**2)
  print(name,losses[-1]); plt.semilogy(range(1,T+1),losses,label=name)
 plt.xlabel('Update');plt.ylabel('Loss');plt.legend();plt.show()
