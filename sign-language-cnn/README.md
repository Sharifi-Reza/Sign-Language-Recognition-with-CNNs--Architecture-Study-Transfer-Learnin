# Sign-Language Recognition with CNNs

Convolutional neural networks for classifying static American Sign Language letters from the **Sign Language MNIST** dataset, built in **PyTorch**. The project compares CNN design choices (kernel size, pooling, depth), measures the effect of data augmentation, and benchmarks a small custom CNN against a fine-tuned **ResNet18**, looking at **accuracy and model size** together.

## Results

| Model | Parameters | fp32 weights | Test accuracy |
|---|---:|---:|---:|
| Baseline CNN (2 conv, 3×3, max-pool) | 423,577 | ≈ 1.7 MB | 90.63% |
| Large-kernel CNN (2 conv, 5×5) | 456,857 | ≈ 1.8 MB | 91.22% |
| Avg-pool CNN (2 conv, 3×3, avg-pool) | 423,577 | ≈ 1.7 MB | 87.06% |
| Deeper CNN (3 conv, 3×3, max-pool) | **243,481** | ≈ 1.0 MB | 94.14% |
| Deeper CNN + augmentation | **243,481** | ≈ 1.0 MB | **98.70%** |
| ResNet18 (pretrained, partial fine-tuning) | 11,189,337 | ≈ 44.8 MB | 99.68% |

Accuracies are from the last training epoch on the 7,172-image test split.

## Key findings

- **Deeper and smaller at the same time.** Adding a third conv + pooling block shrinks the final feature map from 7×7 to 3×3, so the first fully-connected layer gets much smaller. The 3-layer CNN has **43% fewer parameters** than the 2-layer baseline and is **3.5 points more accurate**.
- **Larger kernels are not worth it here.** Going from 3×3 to 5×5 kernels adds parameters and about 2.8× the convolution compute for almost no accuracy gain.
- **Max pooling beats average pooling** for this task (90.6% vs 87.1%), likely because it keeps the sharp finger and hand edges that distinguish the signs.
- **Augmentation fixes the overfitting.** Without it, the models reach 100% training accuracy while test accuracy stays at 90–94%. Random rotations (±15°) and translations (±10%) bring the Deeper CNN to 98.7%. Horizontal flips are deliberately avoided, because mirroring can change a sign's meaning.
- **Transfer learning costs a lot of model.** ResNet18 is the most accurate (99.7% after 3 epochs), only about 1 point ahead, but it needs about **46× more parameters** and a 16× larger input (images upsampled to 112×112). On a resource-constrained device, the 243k-parameter augmented CNN is the better trade-off.

## Dataset

[Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) on Kaggle: 28×28 grayscale images of 24 static ASL letters. J and Z are excluded because they involve motion. There are 27,455 training images and 7,172 test images.

The data is **not included** in this repository. Download `sign_mnist_train.csv` and `sign_mnist_test.csv` from Kaggle and place them next to the notebook.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook sign_language_cnn.ipynb
```

Everything runs on a CPU. The ResNet18 section is the slowest part, and it downloads the ImageNet-pretrained weights through `torchvision` the first time it runs.

## Repository structure

```
sign_language_cnn.ipynb   # full workflow: data, models, experiments, analysis
requirements.txt
README.md
```

## Notes and limitations

- The test split was also used to monitor training each epoch. There is no separate validation set, so the reported numbers are slightly optimistic.
- Each configuration was trained once with a fixed seed (`torch.manual_seed(42)`). Run-to-run variation of about ±1 point is expected.
- Parameter counts cover all model parameters. For ResNet18, only `layer4` and the classifier head were trained; the rest was kept frozen.

## Context

This started as a course project for Applied Data Science (2026) at Sharif University of Technology and was then cleaned up and extended with the model-size analysis.

**Author:** Mohammadreza Sharifi · [github.com/Sharifi-Reza](https://github.com/Sharifi-Reza)
