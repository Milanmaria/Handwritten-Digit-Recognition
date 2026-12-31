from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
digits = load_digits()
number = 5
indices = [i for i,label in enumerate(digits.target) if label==number][:5]
fig,axes = plt.subplots(1,5,figsize=(10,3))
for ax,index in zip(axes,indices):
    ax.imshow(digits.images[index],cmap="gray_r")
    ax.set_title(f"Label:{digits.target[index]}")
plt.tight_layout()
plt.show()    