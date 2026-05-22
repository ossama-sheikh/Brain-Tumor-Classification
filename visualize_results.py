import matplotlib.pyplot as plt
import numpy as np

# 1. Data including Transfer Learning
classes = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary', 'Total Accuracy']

# Results from your latest evaluation run
ann_scores      = [0.68, 0.69, 0.91, 0.83, 0.78]
cnn_base_scores = [0.80, 0.84, 0.93, 0.93, 0.88]
cnn_aug_scores  = [0.86, 0.91, 0.96, 0.98, 0.93]
resnet_scores   = [0.88, 0.93, 0.95, 0.97, 0.93]
mobilenet_scores= [0.89, 0.93, 0.96, 0.99, 0.94]

x = np.arange(len(classes))
width = 0.15  # Slimmer bars to fit 5 models

fig, ax = plt.subplots(figsize=(14, 8))

# Plotting all 5 models
ax.bar(x - 2*width, ann_scores, width, label='ANN', color='#e74c3c')
ax.bar(x - width, cnn_base_scores, width, label='CNN Base', color='#3498db')
ax.bar(x, cnn_aug_scores, width, label='CNN Aug', color='#2ecc71')
ax.bar(x + width, resnet_scores, width, label='ResNet18 (TL)', color='#9b59b6')
ax.bar(x + 2*width, mobilenet_scores, width, label='MobileNetV2 (TL)', color='#f1c40f')

# Aesthetics
ax.set_ylabel('F1-Score / Accuracy')
ax.set_title('The Road to 94%: Brain Tumor Model Comparison', fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.set_ylim(0, 1.15)
ax.legend(loc='upper left', ncol=3)

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('ultimate_comparison_chart.png')
print("The ultimate comparison chart has been saved!")
plt.show()