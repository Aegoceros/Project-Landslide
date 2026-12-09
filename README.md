# Project-Landslide

**-->** Landslides represent one of the most perilous and recurrent geo-hazards in the Himalayan orogen, where high seismic activity, steep topography, fragile lithology, intense monsoon cloudbursts, and rapid infrastructure growth converge. This academic project, developed for the **Artificial Intelligence (EC-422)** course, builds a complete, reproducible **Deep Learning and Machine Learning Landslide Susceptibility Early Warning System** for **Himachal Pradesh, India**.

Using a curated dataset of **12,409 observations** (6,531 confirmed landslide inventory records from the Geological Survey of India and 5,878 non-landslide pseudo-absences), the project evaluates seven primary geo-environmental predictors. We implement a **spatially grouped cross-validation strategy** (`GroupShuffleSplit` by coordinate IDs) to eliminate spatial autocorrelation data leakage, benchmark three classical Machine Learning algorithms (**Logistic Regression**, **Random Forest**, **XGBoost**), construct an end-to-end **Deep Learning Multilayer Perceptron (MLP)**, and deploy an interactive inference pipeline with empirical risk classification.

## Deep Learning Architecture

The Deep Learning Multilayer Perceptron (MLP) was constructed specifically for tabular susceptibility classification:

```
Input (7 Features)
  │
  ▼
Dense Layer (64 Neurons, ReLU)
  │
  ▼
Dense Layer (32 Neurons, ReLU)
  │
  ▼
Dense Layer (16 Neurons, ReLU)
  │
  ▼
Output Layer (1 Neuron, Sigmoid) --> Probability P(Landslide) in [0, 1]
```

- **Weight Initialization:** He (Kaiming) Normal initialization for ReLU layers; Xavier/Glorot for output.
- **Loss Function:** Binary Cross-Entropy Loss.
- **Optimization:** Adam Optimizer ($\alpha = 0.002, \beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$).
- **Regularization:** Early Stopping with patience = 12 epochs on validation loss.


