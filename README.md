# Assignment 3: Generative AI 

This repository contains the implementations for Assignment 3, which focuses on advanced Generative Adversarial Networks (GANs). The project consists of three major questions covering mode collapse mitigation, paired image-to-image translation, and unpaired image-to-image translation. All models were designed and trained to run on Kaggle using a Dual GPU T4 x2 accelerator.

---

## Question 1: Tackling Mode Collapse in GANs
**Objective:** Design and implement a GAN system to address mode collapse by improving training stability.

### Overview
This section demonstrates how advanced loss functions improve training stability and image diversity by comparing a standard **Deep Convolutional GAN (DCGAN)** against a **Wasserstein GAN with Gradient Penalty (WGAN-GP)**.

*   **Datasets Used:** 
    *   [Pokemon Sprites](https://www.kaggle.com/datasets/jackemartin/pokemon-sprites)
    *   [Anime Faces (64x64)](https://www.kaggle.com/datasets/soumikrakshit/anime-faces)
*   **Data Preparation:** Images are resized to 64x64 and normalized to the range `[-1, 1]`.

### Architectures
1. **Baseline Model: DCGAN**
    *   **Input Noise (z):** 100-dimensional vector
    *   **Generator:** Transposed Convolutions, BatchNorm, ReLU (Tanh for output)
    *   **Discriminator:** Convolutions, LeakyReLU (Sigmoid for output)
    *   **Loss Function:** Binary Cross Entropy Loss (BCE)
2. **Advanced Model: WGAN-GP**
    *   **Critic (Replaces Discriminator):** No sigmoid activation on the output
    *   **Loss Function:** Wasserstein Loss with Gradient Penalty (λ = 10)
    *   **Updates:** Critic updates 5 times per Generator update. 

### Training Setup
*   **Optimizer:** Adam (`lr=0.0002`, betas=`(0.5, 0.999)`)
*   **Techniques used:** Mixed Precision (`torch.cuda.amp`), batch size adjustments (e.g., 64) to fit Kaggle T4x2, and model checkpointing.

### Deliverables
*   **Jupyter Notebook:** Full PyTorch implementation of DCGAN and WGAN-GP.
*   **Visualizations & Training Logs:** Loss curves for Generator and Discriminator/Critic over epochs. Generated image grids for model comparison.
*   **App Deployment:** Gradio/Streamlit app to interactively generate and compare outputs from DCGAN vs WGAN-GP.

---

## Question 2: Doodle-to-Real Image Translation (Pix2Pix)
**Objective:** Implement Pix2Pix (Conditional GAN) for paired image-to-image translation and colorization.

*   **Architecture:** U-Net based Generator and PatchGAN Discriminator.
*   **Losses:** Adversarial Loss (BCE) combined with L1 Reconstruction Loss.
*   **Datasets:** CUHK Face Sketch Database / Anime Sketch Colorization Pair.
*   **Deliverables:** Implementation notebook, quantitative evaluation using SSIM and PSNR, and an interactive Gradio deployment widget.

---

## Question 3: Unpaired Sketch ↔ Photo Translation (CycleGAN)
**Objective:** Implement CycleGAN for unpaired image-to-image translation.

*   **Architecture:** ResNet-based Generator (6 residual blocks) and PatchGAN Discriminator. 
*   **Techniques used:** Image Buffers for historical image pooling to improve discriminator stability.
*   **Losses:** Least Squares Adversarial Loss (MSE), Cycle Consistency Loss (L1), and Identity Loss (L1).
*   **Dataset:** Sketchy Dataset (Photos and Sketches).
*   **Deliverables:** Implementation notebook, qualitative/evaluation metrics (SSIM & PSNR), and final model weights.

---

## Environment & Instructions
*   **Platform:** [Kaggle](https://www.kaggle.com/)
*   **Hardware:** Set Accelerator to **GPU T4 x2**.

### How to Run
1. Upload the respective `.ipynb` notebook file to Kaggle.
2. Add the corresponding datasets listed in the specifications using Kaggle's "Add Data" feature.
3. Run all cells sequentially. The notebooks automatically handle subsetting (if configured) and mixed-precision training.
4. To view the final report containing code and summaries for Q2 and Q3, refer to the included `Assignment_3_Report_and_Code.docx` file.

### App Deployments
*   Each notebook contains code to mount a **Gradio** web-interface at the end of execution. Run the final cell in the notebook to launch the live Gradio share link, allowing you to upload custom inputs or test the noise generators directly from the browser.
